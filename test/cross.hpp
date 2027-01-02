/**
 *  @file test/cross.hpp
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Kernel-level checks, shared by the family suites and the per-architecture cross files.
 *
 *  Every check takes its kernels by pointer and holds them to known answers, or to the serial
 *  kernel of the same operation. The family files run them over the dispatch points, and each
 *  @c cross_<arch>.cpp over its architecture's kernels by name, one gate per capability.
 *
 *  Nothing here may reach a dispatch point or the C++ layer of `stringzilla.hpp`, because the
 *  header-only test runs these checks, where every dispatch point is a stub.
 */
#pragma once
#ifndef STRINGZILLA_TEST_CROSS_HPP_
#define STRINGZILLA_TEST_CROSS_HPP_

#include "stringzilla/stringzilla.h" // `sz_size_t`, `sz_strings_view_t`

#include <cctype>  // `std::toupper`
#include <cmath>   // `std::fabs`, `std::nextafter`, `std::lround`
#include <cstdint> // `std::uint64_t`
#include <cstring> // `std::memcmp`, `std::memset`

#include <algorithm>   // `std::sort`, `std::unique`, `std::shuffle`, `std::fill_n`
#include <array>       // `std::array`
#include <limits>      // `std::numeric_limits`
#include <map>         // `std::map`, the block sizes a sized heap remembers
#include <numeric>     // `std::accumulate`
#include <memory>      // `std::unique_ptr`, texts in blocks of exactly their bytes
#include <random>      // `std::uniform_int_distribution`
#include <set>         // `std::set`, the window-overlap oracle and intersection pairs
#include <span>        // `std::span`, the oracles' caller-owned outputs
#include <string>      // `std::string`
#include <string_view> // `std::string_view`
#include <vector>      // `std::vector`

#include "harness.hpp" // `expect_equal`, `split_mix_generator_t`
#include "utf8.hpp"    // `utf8_segment_backend_t`, `encoded_rune_`

namespace ashvardanian::stringzilla::test {

#pragma region Compare

/** Lengths every comparison and byte-scan size ladder switches at, and the tails whole-tape kernels
 *  copy aside at 66, 130 and 448 bytes, plus one either side of each. */
inline constexpr sz_size_t backend_ladder_lengths_[] = {1,  7,  8,  9,   15,  16,  17,  31,  32,  33,  63,  64,
                                                        65, 66, 67, 127, 128, 129, 130, 131, 255, 447, 448, 449};

/** One backend's comparison kernels: a capability's, or the dispatch points in their shape. */
struct compare_backend_t {
    char const *name;
    sz_kernel_equal_t equal = nullptr;
    sz_kernel_order_t order = nullptr;
};

/**
 *  @brief Holds one comparison backend to hand-verifiable pairs, then sweeps it across the lengths
 *      its size ladder switches at.
 *
 *  Every backend delegates to serial below its vector width, so the three-byte literals never reach
 *  the vectorized body at all. The overlapping-load boundaries at 8, 16, 32 and 64 are where these
 *  ladders break, and a mismatch is placed at the front, the middle and the last byte of each
 *  length to catch a tail that reads one byte too few or one too many.
 */
inline void check_compare_unit_(compare_backend_t const &backend) {
    sz_kernel_equal_t const equal = backend.equal;
    sz_kernel_order_t const order = backend.order;
    expect_equal(kernel_result<sz_ordering_t>(order, "abc", 3, "abc", 3), sz_equal_k);     // Equal strings
    expect_equal(kernel_result<sz_ordering_t>(order, "abc", 3, "abd", 3), sz_less_k);      // Differ in the last byte
    expect_equal(kernel_result<sz_ordering_t>(order, "abd", 3, "abc", 3), sz_greater_k);   // Differ in the last byte
    expect_equal(kernel_result<sz_ordering_t>(order, "ab", 2, "abc", 3), sz_less_k);       // Prefix orders before
    expect_equal(kernel_result<sz_ordering_t>(order, "abc", 3, "ab", 2), sz_greater_k);    // Longer orders after
    expect_equal(kernel_result<sz_bool_t>(equal, "abc", "abc", 3), sz_true_k);             // Identical bytes
    expect_equal(kernel_result<sz_bool_t>(equal, "abc", "abd", 3), sz_false_k);            // Differing bytes
    expect_equal(kernel_result<sz_ordering_t>(order, nullptr, 0, nullptr, 0), sz_equal_k); // Two null empty strings
    expect_equal(kernel_result<sz_ordering_t>(order, nullptr, 0, "a", 1), sz_less_k);      // A null empty one first
    expect_equal(kernel_result<sz_ordering_t>(order, "a", 1, nullptr, 0), sz_greater_k);   // A null empty one last
    expect_equal(kernel_result<sz_bool_t>(equal, nullptr, nullptr, 0), sz_true_k);         // Null empty bytes

    std::string left, right;
    for (sz_size_t const length : span_over(backend_ladder_lengths_)) {
        left.assign((std::size_t)length, 'a');

        right = left;
        if (kernel_result<sz_bool_t>(equal, left.data(), right.data(), length) != sz_true_k) {
            fmt::println(stderr, "{}: equal() denied identical {}-byte inputs", backend.name, (std::size_t)length);
            expect_true(false, "Comparison backend must accept identical inputs at every ladder length");
        }
        expect_equal(kernel_result<sz_ordering_t>(order, left.data(), length, right.data(), length), sz_equal_k,
                     "Comparison backend must order two identical inputs as equal");

        sz_size_t const positions[] = {0, length / 2, length - 1};
        for (sz_size_t const position : span_over(positions)) {
            right = left, right[(std::size_t)position] = 'b'; // ? 'b' sorts after 'a', so `left` is the lesser
            if (kernel_result<sz_bool_t>(equal, left.data(), right.data(), length) != sz_false_k) {
                fmt::println(stderr, "{}: equal() missed a difference at byte {} of {}", backend.name,
                             (std::size_t)position, (std::size_t)length);
                expect_true(false, "Comparison backend must see a single differing byte at every ladder length");
            }
            expect_equal(kernel_result<sz_ordering_t>(order, left.data(), length, right.data(), length), sz_less_k,
                         "Comparison backend must order the byte-decreased input as lesser");
            expect_equal(kernel_result<sz_ordering_t>(order, right.data(), length, left.data(), length), sz_greater_k,
                         "Comparison backend must order the byte-increased input as greater");
        }
    }
}

#pragma endregion Compare

#pragma region Strings

/** One backend's collection kernels: a capability's, or the dispatch points in their shape. */
struct strings_backend_t {
    char const *name;
    sz_kernel_strings_to_tape_t to_tape = nullptr;
    sz_kernel_strings_to_rows_t to_rows = nullptr;
    sz_kernel_strings_escape_t escape = nullptr;
    sz_kernel_strings_unescape_t unescape = nullptr;
    sz_kernel_strings_lookup_t lookup = nullptr;
    sz_kernel_strings_normalize_t normalize = nullptr;
    sz_kernel_strings_split_t split = nullptr;
    sz_kernel_strings_split_lines_t split_lines = nullptr;
    sz_kernel_strings_join_t join = nullptr;
};

/** The serial collection kernels, every other backend's reference. */
inline strings_backend_t strings_serial_backend_() noexcept {
    return {"serial",
            sz_strings_to_tape_serial,
            sz_strings_to_rows_serial,
            sz_strings_escape_serial,
            sz_strings_unescape_serial,
            sz_strings_lookup_serial,
            sz_strings_normalize_serial,
            sz_strings_split_serial,
            sz_strings_split_lines_serial,
            sz_strings_join_serial};
}

/** Every escape kind, in the order of @c sz_escape_kind_t. */
inline constexpr sz_escape_kind_t escape_kinds_[] = {
    sz_escape_json_k,    sz_escape_hex_k, sz_escape_html_k,       sz_escape_url_k,
    sz_escape_console_k, sz_escape_csv_k, sz_escape_json_ascii_k,
};

/** The name failures report @p kind by. */
inline char const *escape_kind_name_(sz_escape_kind_t kind) noexcept {
    char const *const names[] = {"json", "hex", "html", "url", "console", "csv", "json_ascii"};
    return names[kind];
}

/** Every normalization form, in the order of @c sz_normal_form_t. */
inline constexpr sz_normal_form_t normal_forms_[] = {
    sz_normal_form_nfd_k,  sz_normal_form_nfc_k,           sz_normal_form_nfkd_k,
    sz_normal_form_nfkc_k, sz_normal_form_nfkc_casefold_k,
};

/** A verb that writes a tape, as the checks loop over them: gathering, a lookup through a table
 *  that changes every byte, escaping and unescaping, the only ones that read @c kind, or
 *  normalizing, the only one that reads @c form. */
struct strings_verb_t {
    sz_kernel_kind_t kernel;
    sz_escape_kind_t kind = sz_escape_json_k;
    sz_normal_form_t form = sz_normal_form_nfd_k;
};

/** The name failures report @p verb by: its kernel, then the kind or the form it reads. */
inline std::string strings_verb_name_(strings_verb_t verb) {
    char const *const forms[] = {"nfd", "nfc", "nfkd", "nfkc", "nfkc_casefold"};
    std::string name = sz_kernel_name(verb.kernel);
    if (verb.kernel == sz_kernel_strings_escape_k || verb.kernel == sz_kernel_strings_unescape_k)
        name += fmt::format(" {}", escape_kind_name_(verb.kind));
    else if (verb.kernel == sz_kernel_strings_normalize_k) name += fmt::format(" {}", forms[verb.form]);
    return name;
}

/** Every verb that writes a tape: gathering, the lookup, every escape kind both ways, and every
 *  normalization form. */
inline std::vector<strings_verb_t> strings_verbs_() {
    std::vector<strings_verb_t> verbs {{sz_kernel_strings_to_tape_k}, {sz_kernel_strings_lookup_k}};
    for (sz_escape_kind_t const kind : escape_kinds_)
        verbs.push_back({sz_kernel_strings_escape_k, kind}), verbs.push_back({sz_kernel_strings_unescape_k, kind});
    for (sz_normal_form_t const form : normal_forms_)
        verbs.push_back({sz_kernel_strings_normalize_k, sz_escape_json_k, form});
    return verbs;
}

/** Each of @p strings brought into @p form alone by @c sz_utf8_normalize_serial, the oracle a
 *  normalized collection must match, demanding it stay within the bound that sizes the
 *  collection's scratch. */
inline std::vector<std::string> normalized_alone_(std::vector<std::string> const &strings, sz_normal_form_t form) {
    std::vector<std::string> normalized;
    for (std::string const &string : strings) {
        std::string output(sz_utf8_normalize_target_capacity(string.size() + 1, form), '\0');
        sz_size_t const length = kernel_result<sz_size_t>(sz_utf8_normalize_serial, string.data(), string.size(), form,
                                                          output.data());
        expect_true(length <= sz_utf8_normalize_target_capacity(string.size(), form));
        output.resize(length);
        normalized.push_back(std::move(output));
    }
    return normalized;
}

/** What a call that writes a tape left behind: its status, the first malformed string an unescape
 *  names, the payload its last offset says an output too large for the tape needs, zero when it
 *  fit, the parts a split counts, and the strings the tape holds, as a refused call left them. */
struct strings_outcome_t {
    sz_status_t status = sz_success_k;
    sz_size_t malformed_index = 0;
    std::vector<std::string> strings;
    sz_size_t overflow = 0;
    sz_size_t count = 0;

    /** Refusals match by status alone, as each leaves whatever tape it started from. */
    bool operator==(strings_outcome_t const &other) const {
        bool const written = status == sz_success_k || status == sz_invalid_utf8_k;
        return status == other.status && malformed_index == other.malformed_index && overflow == other.overflow &&
               (!written || (strings == other.strings && count == other.count));
    }
};

/** Spells @p outcome out in the report of a failed check. */
inline std::string format_as(strings_outcome_t const &outcome) {
    return fmt::format("{{status {}, malformed index {}, overflow {}, count {}, strings {}}}",
                       fmt::underlying(outcome.status), outcome.malformed_index, outcome.overflow, outcome.count,
                       outcome.strings);
}

/**
 *  @brief A heap that remembers each block's size and counts every call naming another one, since
 *      a span's blocks are sized by its offsets alone and sized deallocators rely on that.
 *
 *  Zero-byte blocks are null, as with @c sz_allocator_init_heap, so a kernel must not mistake one
 *  for a failed allocation. A pointer it never handed out is left alone and counted. Growths and
 *  shrinks can be rationed, to refuse one at every step a kernel takes; freeing always succeeds.
 */
struct size_checked_heap_t {
    std::map<void *, sz_size_t> blocks;
    std::size_t mismatches = 0;

    /** Calls that allocate or grow a block left to grant, refusing every one after them. */
    std::size_t growths_left = (std::numeric_limits<std::size_t>::max)();

    /** Calls that shrink a block but keep it left to grant, refusing every one after them. */
    std::size_t shrinks_left = (std::numeric_limits<std::size_t>::max)();
    sz_allocator_t allocator {};

    size_checked_heap_t() noexcept {
        allocator.allocate = +[](sz_size_t bytes, void *handle, sz_stream_t) -> void * {
            return static_cast<size_checked_heap_t *>(handle)->resize(nullptr, 0, bytes);
        };
        allocator.reallocate = +[](void *pointer, sz_size_t old_bytes, sz_size_t new_bytes, void *handle,
                                   sz_stream_t) -> void * {
            return static_cast<size_checked_heap_t *>(handle)->resize(pointer, old_bytes, new_bytes);
        };
        allocator.free = +[](void *pointer, sz_size_t bytes, void *handle, sz_stream_t) {
            static_cast<size_checked_heap_t *>(handle)->resize(pointer, bytes, 0);
        };
        allocator.handle = this;
    }
    size_checked_heap_t(size_checked_heap_t const &) = delete;
    size_checked_heap_t &operator=(size_checked_heap_t const &) = delete;

    /** Resizes the block at @p pointer, null when empty, from @p old_bytes to @p new_bytes. */
    void *resize(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes) noexcept {
        auto const block = blocks.find(pointer);
        bool const known = pointer ? block != blocks.end() && block->second == old_bytes : old_bytes == 0;
        mismatches += !known;
        std::size_t &left = new_bytes > old_bytes ? growths_left : shrinks_left;
        if (new_bytes && new_bytes != old_bytes) {
            if (!left) return nullptr;
            --left;
        }
        if (pointer && block == blocks.end()) return nullptr;
        if (pointer) blocks.erase(block);
        void *resized = nullptr;
        if (new_bytes) resized = std::realloc(pointer, new_bytes);
        else std::free(pointer);
        if (resized) blocks[resized] = new_bytes;
        return resized;
    }
};

/** Offset @p index of @p tape, whichever its width. */
inline sz_u64_t span_offset_(sz_strings_span_t const &tape, sz_size_t index) noexcept {
    return tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.offsets[index] : tape.data.u64_tape.offsets[index];
}

/** The strings @p tape holds, copied out. */
inline std::vector<std::string> strings_in_(sz_strings_span_t const &tape) {
    sz_cptr_t const data = tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.data : tape.data.u64_tape.data;
    std::vector<std::string> strings;
    for (sz_size_t index = 0; index != tape.count; ++index) {
        sz_u64_t const start = span_offset_(tape, index), end = span_offset_(tape, index + 1);
        // A string ending past the payload of a tape that did not fit holds no bytes.
        if (end > tape.payload_bytes) strings.emplace_back();
        else strings.emplace_back(data + start, (std::size_t)(end - start));
    }
    return strings;
}

/** Copies @p strings into a span of @p layout whose blocks come from @p allocator, sized as kernels
 *  size them, to reuse as an output or to read in place. */
inline sz_strings_span_t span_from_(std::vector<std::string> const &strings, sz_strings_layout_t layout,
                                    sz_allocator_t &allocator) {
    std::size_t payload_bytes = 0;
    for (std::string const &string : strings) payload_bytes += string.size();
    sz_ptr_t const data = static_cast<sz_ptr_t>(allocator.allocate(payload_bytes, allocator.handle, nullptr));
    auto const filled = [&]<typename offset_type_>(offset_type_ *offsets) {
        std::size_t offset = 0;
        for (std::size_t index = 0; index != strings.size(); ++index) {
            offsets[index] = static_cast<offset_type_>(offset);
            std::copy(strings[index].begin(), strings[index].end(), data + offset);
            offset += strings[index].size();
        }
        offsets[strings.size()] = static_cast<offset_type_>(offset);
        return offsets;
    };
    sz_size_t const offsets_count = strings.size() + 1;
    sz_strings_span_t span {};
    span.layout = layout, span.count = strings.size(), span.payload_bytes = payload_bytes;
    if (layout == sz_strings_u32_tape_k)
        span.data.u32_tape.data = data, span.data.u32_tape.offsets = filled(static_cast<sz_u32_t *>(allocator.allocate(
                                            offsets_count * sizeof(sz_u32_t), allocator.handle, nullptr)));
    else
        span.data.u64_tape.data = data, span.data.u64_tape.offsets = filled(static_cast<sz_u64_t *>(allocator.allocate(
                                            offsets_count * sizeof(sz_u64_t), allocator.handle, nullptr)));
    return span;
}

/** A view and the name failures report it by. */
struct named_strings_t {
    char const *name;
    sz_strings_view_t view;
};

/**
 *  @brief The same strings in every layout a kernel reads: a tape of 32-bit offsets, one of 64-bit
 *      offsets, an accessor over views, and a slice of a tape whose first offset is above zero.
 *
 *  Its views point into it, so it never copies or moves.
 */
class strings_layouts_t {

    /** A string only the slice skips, then every string back to back, ending where its allocation
     *  does, so a kernel reading past the last string trips the address sanitizer. */
    std::vector<char> payload_;
    std::vector<sz_u32_t> u32_offsets_, prefixed_offsets_;
    std::vector<sz_u64_t> u64_offsets_;
    std::vector<sz_string_view_t> views_;

  public:
    explicit strings_layouts_t(std::vector<std::string> const &strings) {
        std::string payload = "skipped";
        prefixed_offsets_ = {0, static_cast<sz_u32_t>(payload.size())};
        u32_offsets_ = {0}, u64_offsets_ = {0};
        for (std::string const &string : strings) {
            payload += string;
            prefixed_offsets_.push_back(static_cast<sz_u32_t>(payload.size()));
            u32_offsets_.push_back(prefixed_offsets_.back() - prefixed_offsets_[1]);
            u64_offsets_.push_back(u32_offsets_.back());
        }
        payload_.assign(payload.begin(), payload.end());
        for (std::size_t index = 0; index != strings.size(); ++index)
            views_.push_back({payload_.data() + prefixed_offsets_[index + 1], strings[index].size()});
    }
    strings_layouts_t(strings_layouts_t const &) = delete;
    strings_layouts_t &operator=(strings_layouts_t const &) = delete;

    /** The tape of 32-bit offsets, the layout every kernel writes. */
    sz_strings_view_t u32_tape() const noexcept {
        sz_strings_view_t view;
        view.layout = sz_strings_u32_tape_k, view.count = views_.size();
        view.data.u32_tape.data = payload_.data() + prefixed_offsets_[1];
        view.data.u32_tape.offsets = u32_offsets_.data();
        return view;
    }

    /** Every layout, by name. */
    std::array<named_strings_t, 4> all() const noexcept {
        sz_strings_view_t u64_tape, accessor, prefixed, slice;
        u64_tape.layout = sz_strings_u64_tape_k, u64_tape.count = views_.size();
        u64_tape.data.u64_tape.data = payload_.data() + prefixed_offsets_[1];
        u64_tape.data.u64_tape.offsets = u64_offsets_.data();
        sz_strings_from_string_views(views_.data(), views_.size(), &accessor);
        prefixed.layout = sz_strings_u32_tape_k, prefixed.count = views_.size() + 1;
        prefixed.data.u32_tape.data = payload_.data(), prefixed.data.u32_tape.offsets = prefixed_offsets_.data();
        sz_strings_slice(&prefixed, 1, 1, views_.size(), nullptr, &slice);
        return {{{"a 32-bit tape", u32_tape()},
                 {"a 64-bit tape", u64_tape},
                 {"an accessor", accessor},
                 {"a slice", slice}}};
    }
};

/** A caller's tape of 32-bit offsets, or 64-bit ones in @p layout, for @p count strings over
 *  @p payload_bytes, every byte and offset filled so that one a verb leaves unwritten shows. */
struct tape_buffers_t {
    std::vector<char> payload;
    std::vector<sz_u32_t> offsets;
    std::vector<sz_u64_t> wide_offsets;

    tape_buffers_t(sz_size_t count, sz_size_t payload_bytes, sz_strings_layout_t layout = sz_strings_u32_tape_k)
        : payload(payload_bytes, '#') {
        if (layout == sz_strings_u32_tape_k) offsets.assign(count + 1, 0xFFFFFFFFu);
        else wide_offsets.assign(count + 1, ~sz_u64_t {0});
    }

    sz_strings_span_t span() noexcept {
        sz_strings_span_t tape {};
        tape.payload_bytes = payload.size();
        if (wide_offsets.empty())
            tape.layout = sz_strings_u32_tape_k, tape.count = offsets.size() - 1,
            tape.data.u32_tape.data = payload.data(), tape.data.u32_tape.offsets = offsets.data();
        else
            tape.layout = sz_strings_u64_tape_k, tape.count = wide_offsets.size() - 1,
            tape.data.u64_tape.data = payload.data(), tape.data.u64_tape.offsets = wide_offsets.data();
        return tape;
    }
};

/** The payload bytes @p verb writes at most for @p count strings spanning @p bytes together. */
inline sz_size_t strings_bound_(strings_verb_t verb, sz_size_t count, sz_size_t bytes) {
    sz_workspace_t workspace {};
    sz_size_t capacity = bytes;
    if (verb.kernel == sz_kernel_strings_escape_k)
        expect_equal(sz_strings_escape_workspace_serial(count, bytes, verb.kind, &capacity, &workspace, nullptr),
                     sz_success_k);
    if (verb.kernel == sz_kernel_strings_normalize_k)
        expect_equal(sz_strings_normalize_workspace_serial(count, bytes, verb.form, &capacity, &workspace, nullptr),
                     sz_success_k);
    return capacity;
}

/** The lengths of <tt>strings[order[i]]</tt>, or of the first @p count strings without @p order. */
inline std::vector<sz_size_t> strings_lengths_(sz_strings_view_t const &strings, sz_size_t const *order,
                                               sz_size_t count) {
    std::vector<sz_size_t> indices(count);
    std::vector<sz_string_view_t> views(count);
    for (sz_size_t position = 0; position != count; ++position) indices[position] = order ? order[position] : position;
    if (count) sz_strings_get_(&strings, indices.data(), count, views.data());
    std::vector<sz_size_t> lengths(count);
    for (sz_size_t position = 0; position != count; ++position) lengths[position] = views[position].length;
    return lengths;
}

/** Calls @p verb of @p backend into the caller's @p tape, the malformed word landing in
 *  @c reports[1], and reads back what it left: offsets from zero that never fall, unless a lookup
 *  mapped the tape in place, or for a refused call the tape as it was. A @p device kernel runs on
 *  its stream, joined before the read. */
inline strings_outcome_t strings_outcome_(strings_backend_t const &backend, strings_verb_t verb,
                                          sz_strings_view_t const &strings, sz_size_t const *order, sz_size_t count,
                                          sz_strings_span_t const &tape, sz_size_t *reports, void *workspace = nullptr,
                                          sz_size_t workspace_bytes = 0, device_backend_t const *device = nullptr) {
    static std::array<char, 256> const rotation = [] {
        std::array<char, 256> table {};
        for (std::size_t index = 0; index != table.size(); ++index) table[index] = static_cast<char>(index + 1);
        return table;
    }();
    sz_stream_t const stream = device ? device->stream : nullptr;
    sz_cptr_t const payload = tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.data : tape.data.u64_tape.data;
    std::vector<char> const prior_payload(payload, payload + (payload ? tape.payload_bytes : 0));
    std::vector<sz_u64_t> prior_offsets;
    bool const has_offsets = tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.offsets != nullptr
                                                                  : tape.data.u64_tape.offsets != nullptr;
    for (sz_size_t index = 0; has_offsets && index <= tape.count; ++index)
        prior_offsets.push_back(span_offset_(tape, index));
    reports[0] = reports[1] = STRINGZILLA_SIZE_MAX;
    strings_outcome_t outcome;
    switch (verb.kernel) {
    case sz_kernel_strings_to_tape_k:
        outcome.status = backend.to_tape(&strings, order, count, &tape, workspace, workspace_bytes, stream);
        break;
    case sz_kernel_strings_escape_k:
        outcome.status = backend.escape(&strings, order, count, verb.kind, &tape, workspace, workspace_bytes, stream);
        break;
    case sz_kernel_strings_unescape_k:
        outcome.status = backend.unescape(&strings, order, count, verb.kind, &tape, reports + 1, workspace,
                                          workspace_bytes, stream);
        break;
    case sz_kernel_strings_normalize_k:
        outcome.status = backend.normalize(&strings, order, count, verb.form, &tape, workspace, workspace_bytes,
                                           stream);
        break;
    default:
        outcome.status = backend.lookup(&strings, order, count, rotation.data(), &tape, workspace, workspace_bytes,
                                        stream);
    }
    if (device) expect_equal(sz_stream_synchronize_best(device->capabilities, stream), sz_success_k);
    if (outcome.status != sz_success_k && outcome.status != sz_invalid_utf8_k) {
        expect_true(std::equal(prior_payload.begin(), prior_payload.end(), payload));
        for (sz_size_t index = 0; index != prior_offsets.size(); ++index)
            expect_equal(span_offset_(tape, index), prior_offsets[index]);
        return outcome;
    }
    bool const in_place = verb.kernel == sz_kernel_strings_lookup_k && !order && strings.layout == tape.layout &&
                          (tape.layout == sz_strings_u32_tape_k
                               ? strings.data.u32_tape.offsets == tape.data.u32_tape.offsets
                               : strings.data.u64_tape.offsets == tape.data.u64_tape.offsets);
    expect_true(in_place || span_offset_(tape, 0) == 0);
    for (sz_size_t index = 0; index < count; ++index)
        expect_true(span_offset_(tape, index) <= span_offset_(tape, index + 1));
    sz_strings_span_t written = tape;
    written.count = count;
    outcome.strings = strings_in_(written);
    outcome.overflow = span_offset_(tape, count) > tape.payload_bytes ? span_offset_(tape, count) : 0;
    if (verb.kernel == sz_kernel_strings_unescape_k) outcome.malformed_index = reports[1];
    return outcome;
}

/** Calls @p verb of @p backend on the host into a tape of the payload its kind may need at most,
 *  with scratch for normalizing the longest string. */
inline strings_outcome_t strings_bounded_(strings_backend_t const &backend, strings_verb_t verb,
                                          sz_strings_view_t const &strings, sz_size_t const *order, sz_size_t count) {
    std::vector<sz_size_t> const lengths = strings_lengths_(strings, order, count);
    sz_size_t const bytes = std::accumulate(lengths.begin(), lengths.end(), sz_size_t {0});
    tape_buffers_t tape(count, strings_bound_(verb, count, bytes));
    sz_size_t reports[2];
    return strings_outcome_(backend, verb, strings, order, count, tape.span(), reports);
}

/** A split as the checks run it: at the bytes of @c delimiters as @c kind, or at line breaks for
 *  the @c sz_kernel_strings_split_lines_k kernel. */
struct split_verb_t {
    sz_kernel_kind_t kernel = sz_kernel_strings_split_k;
    sz_split_kind_t kind = sz_split_each_k;
    std::string delimiters = {};
};

/** The name failures report @p verb by: its kernel, then its kind and delimiters. */
inline std::string split_verb_name_(split_verb_t const &verb) {
    if (verb.kernel == sz_kernel_strings_split_lines_k) return sz_kernel_name(verb.kernel);
    std::string delimiters;
    for (char const delimiter : verb.delimiters) delimiters += fmt::format("\\x{:02x}", (unsigned char)delimiter);
    return fmt::format("{} {} at \"{}\"", sz_kernel_name(verb.kernel), verb.kind == sz_split_runs_k ? "runs" : "each",
                       delimiters);
}

/** Every split the checks run: at one byte and at a set with a byte above 0x7F, each and runs, and
 *  at line breaks. */
inline std::vector<split_verb_t> split_verbs_() {
    return {
        {sz_kernel_strings_split_k, sz_split_each_k, " "},
        {sz_kernel_strings_split_k, sz_split_runs_k, " "},
        {sz_kernel_strings_split_k, sz_split_each_k, ",;\xff"},
        {sz_kernel_strings_split_k, sz_split_runs_k, " \t\n\v\f\r"},
        {sz_kernel_strings_split_lines_k},
    };
}

/** Python's `bytes.split(sep)` with each byte of @p delimiters a separator: each ends a part. */
inline std::vector<std::string> split_each_oracle_(std::string_view text, std::string_view delimiters) {
    std::vector<std::string> parts(1);
    for (char const character : text)
        if (delimiters.find(character) != std::string_view::npos) parts.emplace_back();
        else parts.back() += character;
    return parts;
}

/** Python's `bytes.split()` with the bytes of @p delimiters as its whitespace: every run ends a
 *  part, and empty parts are dropped. */
inline std::vector<std::string> split_runs_oracle_(std::string_view text, std::string_view delimiters) {
    std::vector<std::string> parts;
    std::string part;
    for (char const character : text)
        if (delimiters.find(character) == std::string_view::npos) part += character;
        else if (!part.empty()) parts.push_back(part), part.clear();
    if (!part.empty()) parts.push_back(part);
    return parts;
}

/** Python's `str.splitlines()` over the UTF-8 bytes of @p text. */
inline std::vector<std::string> split_lines_oracle_(std::string_view text) {
    auto const byte_at = [&](std::size_t index) { return index < text.size() ? (unsigned char)text[index] : 0u; };
    std::vector<std::string> lines;
    std::string line;
    for (std::size_t index = 0; index < text.size();) {
        unsigned const byte = byte_at(index), next = byte_at(index + 1), after = byte_at(index + 2);
        std::size_t width = 0;
        if (byte == '\r') width = next == '\n' ? 2 : 1;
        else if (byte == '\n' || byte == '\v' || byte == '\f' || byte == 0x1C || byte == 0x1D || byte == 0x1E)
            width = 1;
        else if (byte == 0xC2 && next == 0x85) width = 2;
        else if (byte == 0xE2 && next == 0x80 && (after == 0xA8 || after == 0xA9)) width = 3;
        if (width) lines.push_back(line), line.clear(), index += width;
        else line += text[index++];
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

/** What @p verb must split @p text into. */
inline std::vector<std::string> split_oracle_(split_verb_t const &verb, std::string_view text) {
    if (verb.kernel == sz_kernel_strings_split_lines_k) return split_lines_oracle_(text);
    return verb.kind == sz_split_runs_k ? split_runs_oracle_(text, verb.delimiters)
                                        : split_each_oracle_(text, verb.delimiters);
}

/** Calls @p verb of @p backend over the @p length bytes at @p text into the caller's @p tape. */
inline sz_status_t split_call_(strings_backend_t const &backend, split_verb_t const &verb, sz_cptr_t text,
                               sz_size_t length, sz_strings_span_t const &tape, sz_size_t *count) {
    if (verb.kernel == sz_kernel_strings_split_lines_k) return backend.split_lines(text, length, &tape, count, nullptr);
    sz_byteset_t delimiters;
    sz_byteset_init(&delimiters);
    for (char const delimiter : verb.delimiters) sz_byteset_add(&delimiters, delimiter);
    return backend.split(text, length, &delimiters, verb.kind, &tape, count, nullptr);
}

/** Splits the @p length bytes at @p text with @p backend into the caller's @p tape and reads back
 *  what it left: offsets from zero that never fall, the parts they hold, the part count, and the
 *  bytes the last offset held names past the payload, or for a refused call the tape as it was. */
inline strings_outcome_t split_outcome_(strings_backend_t const &backend, split_verb_t const &verb, sz_cptr_t text,
                                        sz_size_t length, sz_strings_span_t const &tape) {
    sz_cptr_t const payload = tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.data : tape.data.u64_tape.data;
    std::vector<char> const prior_payload(payload, payload + (payload ? tape.payload_bytes : 0));
    bool const has_offsets = tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.offsets != nullptr
                                                                  : tape.data.u64_tape.offsets != nullptr;
    std::vector<sz_u64_t> prior_offsets;
    for (sz_size_t index = 0; has_offsets && index <= tape.count; ++index)
        prior_offsets.push_back(span_offset_(tape, index));
    strings_outcome_t outcome;
    outcome.count = STRINGZILLA_SIZE_MAX;
    outcome.status = split_call_(backend, verb, text, length, tape, &outcome.count);
    if (outcome.status != sz_success_k) {
        expect_equal(outcome.count, STRINGZILLA_SIZE_MAX);
        expect_true(std::equal(prior_payload.begin(), prior_payload.end(), payload));
        for (sz_size_t index = 0; index != prior_offsets.size(); ++index)
            expect_equal(span_offset_(tape, index), prior_offsets[index]);
        return outcome;
    }
    sz_strings_span_t held = tape;
    held.count = min_of(outcome.count, tape.count);
    expect_equal(span_offset_(held, 0), 0);
    for (sz_size_t index = 0; index < held.count; ++index)
        expect_true(span_offset_(held, index) <= span_offset_(held, index + 1));
    outcome.strings = strings_in_(held);
    sz_u64_t const last = span_offset_(held, held.count);
    outcome.overflow = last > tape.payload_bytes ? last : 0;
    return outcome;
}

/** Splits @p text with @p verb of @p backend into blocks of @p layout of exactly its sizes: a call
 *  into no parts counts them, one into that many parts and no payload names their bytes in its last
 *  offset, and a third fills blocks of both sizes, which must fit. */
inline strings_outcome_t split_exact_(strings_backend_t const &backend, split_verb_t const &verb, std::string_view text,
                                      sz_strings_layout_t layout) {
    tape_buffers_t measuring(0, 0, layout);
    strings_outcome_t const measured = split_outcome_(backend, verb, text.data(), text.size(), measuring.span());
    tape_buffers_t sizing(measured.count, 0, layout);
    strings_outcome_t const sized = split_outcome_(backend, verb, text.data(), text.size(), sizing.span());
    tape_buffers_t exact(measured.count, sized.overflow, layout);
    strings_outcome_t const outcome = split_outcome_(backend, verb, text.data(), text.size(), exact.span());
    expect_true(measured.status == sz_success_k && outcome.count == measured.count && outcome.overflow == 0 &&
                outcome.strings.size() == outcome.count);
    return outcome;
}

/** Splits @p text with @p verb of @p backend into exact tapes of both offset widths, into blocks of
 *  the sizes bounding any text of its length between canaries, and into tapes one part or one byte
 *  short, demanding the oracle's parts. */
inline void check_split_spans_(strings_backend_t const &backend, split_verb_t const &verb, std::string_view text) {
    std::vector<std::string> const expected = split_oracle_(verb, text);
    auto const demand = [&](char const *span, strings_outcome_t const &outcome) {
        if (outcome.status == sz_success_k && outcome.strings == expected && outcome.count == expected.size() &&
            outcome.overflow == 0)
            return;
        fmt::println(stderr, "{} of {} bytes into {}: {} instead of {}", split_verb_name_(verb), text.size(), span,
                     outcome, expected);
        fail_backend_(backend.name, "a split disagreed with its oracle");
    };
    demand("an exact 32-bit tape", split_exact_(backend, verb, text, sz_strings_u32_tape_k));
    demand("an exact 64-bit tape", split_exact_(backend, verb, text, sz_strings_u64_tape_k));
    sz_size_t const length = text.size();
    sz_size_t const parts = verb.kernel == sz_kernel_strings_split_lines_k ? length
                            : verb.kind == sz_split_runs_k                 ? sz_size_divide_round_up(length, 2)
                                                                           : length + 1;
    with_guarded_span_(parts, length, [&](sz_strings_span_t &bounded) {
        demand("a bound tape", split_outcome_(backend, verb, text.data(), length, bounded));
    });

    // One part or one byte short of exact keeps the parts that end within the payload, and names
    // the bytes all of them need when it holds every part.
    sz_size_t bytes = 0;
    for (std::string const &part : expected) bytes += part.size();
    auto const demand_prefix = [&](sz_size_t held, sz_size_t payload_bytes) {
        std::vector<std::string> kept(held);
        for (sz_size_t index = 0, room = payload_bytes; index != held && expected[index].size() <= room; ++index)
            room -= expected[index].size(), kept[index] = expected[index];
        tape_buffers_t tape(held, payload_bytes);
        strings_outcome_t const outcome = split_outcome_(backend, verb, text.data(), length, tape.span());
        if (outcome.status == sz_success_k && outcome.strings == kept && outcome.count == expected.size() &&
            outcome.overflow == (payload_bytes < bytes ? bytes : 0))
            return;
        fmt::println(stderr, "{} of {} bytes into {} parts over {} bytes: {} instead of {}", split_verb_name_(verb),
                     length, held, payload_bytes, outcome, kept);
        fail_backend_(backend.name, "a short split kept another prefix");
    };
    if (!expected.empty()) demand_prefix(expected.size() - 1, bytes);
    if (bytes) demand_prefix(expected.size(), bytes - 1);
}

/** Python's `str.join` generalized to rows of @p columns, each framed by @p frames. */
inline std::string join_oracle_(std::vector<std::vector<std::string>> const &columns, std::size_t rows,
                                std::vector<std::string> const &frames, std::string const &between) {
    std::string joined;
    for (std::size_t row = 0; row != rows; ++row) {
        if (row) joined += between;
        joined += frames[0];
        for (std::size_t column = 0; column != columns.size(); ++column)
            joined += columns[column][row], joined += frames[column + 1];
    }
    return joined;
}

/** Joins @p columns with @p backend, measuring first and then writing into exactly that many bytes
 *  between canaries, and demands @p expected. */
inline void check_join_(strings_backend_t const &backend, std::vector<sz_strings_view_t> const &columns,
                        std::size_t rows, std::vector<std::string> const &frames, std::string const &between,
                        std::string const &expected) {
    std::vector<sz_string_view_t> frame_views;
    for (std::string const &frame : frames) frame_views.push_back({frame.data(), frame.size()});
    sz_string_view_t const between_view {between.data(), between.size()};
    sz_size_t length = 0;
    expect_equal(
        backend.join(columns.data(), columns.size(), rows, frame_views.data(), between_view, nullptr, &length, nullptr),
        sz_success_k);
    if (length != expected.size()) fail_backend_(backend.name, "a join measured other than its oracle's length");
    with_guarded_buffer_(length, [&](sz_ptr_t output, std::size_t) {
        expect_equal(backend.join(columns.data(), columns.size(), rows, frame_views.data(), between_view, output,
                                  &length, nullptr),
                     sz_success_k);
        if (std::string_view(output, length) != expected)
            fail_backend_(backend.name, "a join wrote other than its oracle");
    });
}

/** Holds one backend's splits and joins to Python's answers: `bytes.split` at a separator and at
 *  whitespace, `str.splitlines` at every break it knows and at none it does not, and `str.join`
 *  with frames, then joins too long to measure. */
inline void check_strings_split_unit_(strings_backend_t const &backend) {
    using strings_t = std::vector<std::string>;
    auto const split = [&](split_verb_t const &verb, std::string_view text) {
        strings_outcome_t const narrow = split_exact_(backend, verb, text, sz_strings_u32_tape_k);
        expect_equal(split_exact_(backend, verb, text, sz_strings_u64_tape_k), narrow);
        return narrow.strings;
    };

    // `bytes.split(sep)`: a text of n delimiters always makes n + 1 parts, empty ones included.
    split_verb_t const comma {sz_kernel_strings_split_k, sz_split_each_k, ","};
    expect_equal(split(comma, "a,b,,c"), strings_t({"a", "b", "", "c"}));
    expect_equal(split(comma, ""), strings_t({""}));
    expect_equal(split(comma, ",a,"), strings_t({"", "a", ""}));
    expect_equal(split(comma, ","), strings_t({"", ""}));
    expect_equal(split(comma, "abc"), strings_t({"abc"}));
    expect_equal(split({sz_kernel_strings_split_k, sz_split_each_k, ",;"}, "a;b,c"), strings_t({"a", "b", "c"}));

    // `bytes.split()`: every run of whitespace ends one part, and the runs at either end none.
    split_verb_t const whitespace {sz_kernel_strings_split_k, sz_split_runs_k, " \t\n\v\f\r"};
    expect_equal(split(whitespace, ""), strings_t {});
    expect_equal(split(whitespace, "  "), strings_t {});
    expect_equal(split(whitespace, " a  b "), strings_t({"a", "b"}));
    expect_equal(split(whitespace, "\ta\nb\r\n c\f"), strings_t({"a", "b", "c"}));
    expect_equal(split(whitespace, "\v\fx\x1cy"), strings_t({"x\x1cy"}));
    expect_equal(split(whitespace, "a\xC2\xA0z"), strings_t({"a\xC2\xA0z"}));

    // `str.splitlines()`: LF, VT, FF, CR, FS, GS, RS, CR LF as one, NEL, LS and PS, no empty line
    // after a final break, and neither US, a lone 0x85, NBSP nor a near miss of LS a break.
    split_verb_t const lines {sz_kernel_strings_split_lines_k};
    expect_equal(split(lines, ""), strings_t {});
    expect_equal(split(lines, "\n"), strings_t({""}));
    expect_equal(split(lines, "a\nb"), strings_t({"a", "b"}));
    expect_equal(split(lines, "a\n"), strings_t({"a"}));
    expect_equal(split(lines, "a\n\nb"), strings_t({"a", "", "b"}));
    expect_equal(split(lines, "a\r\nb\rc\n"), strings_t({"a", "b", "c"}));
    expect_equal(split(lines, "\r\r\n"), strings_t({"", ""}));
    expect_equal(split(lines, "\n\r"), strings_t({"", ""}));
    expect_equal(split(lines, "a\r"), strings_t({"a"}));
    expect_equal(split(lines, "a\vb\fc"), strings_t({"a", "b", "c"}));
    expect_equal(split(lines, "a\x1c" "b\x1d" "c\x1e" "d"), strings_t({"a", "b", "c", "d"})); // "\x1cb" is one escape
    expect_equal(split(lines, "a\xC2\x85z"), strings_t({"a", "z"}));
    expect_equal(split(lines, "a\xE2\x80\xA8z\xE2\x80\xA9" "c"), strings_t({"a", "z", "c"})); // "\xA9c" is one escape
    expect_equal(split(lines, "\x1f"), strings_t({"\x1f"}));
    expect_equal(split(lines, "a\x85z"), strings_t({"a\x85z"}));
    expect_equal(split(lines, "\xC2\xA0"), strings_t({"\xC2\xA0"}));
    expect_equal(split(lines, "a\xE2\x80\xA7z\xE2\x80\xAA"), strings_t({"a\xE2\x80\xA7z\xE2\x80\xAA"}));

    // No bytes at a null text make one empty part at each delimiter, and no part at all otherwise.
    for (split_verb_t const &verb : split_verbs_()) {
        tape_buffers_t tape(1, 0);
        expect_equal(split_outcome_(backend, verb, nullptr, 0, tape.span()).strings, split_oracle_(verb, ""));
    }

    // A tape of no parts counts them, and short blocks keep the parts that end within the payload,
    // the last offset a tape holds naming the bytes its parts need.
    {
        sz_u32_t first = 7;
        sz_strings_span_t measuring {};
        measuring.layout = sz_strings_u32_tape_k, measuring.data.u32_tape.offsets = &first;
        expect_equal(split_outcome_(backend, comma, "ab,c,d", 6, measuring),
                     strings_outcome_t {sz_success_k, 0, {}, 0, 3});
        expect_equal(first, sz_u32_t {0});
        tape_buffers_t short_offsets(2, 3), no_payload(2, 0), short_payload(3, 2);
        expect_equal(split_outcome_(backend, comma, "a,b,c", 5, short_offsets.span()),
                     strings_outcome_t {sz_success_k, 0, {"a", "b"}, 0, 3});
        expect_equal(split_outcome_(backend, comma, ",,,", 3, no_payload.span()),
                     strings_outcome_t {sz_success_k, 0, {"", ""}, 0, 4});
        expect_equal(split_outcome_(backend, comma, "ab,c,d", 6, short_payload.span()),
                     strings_outcome_t {sz_success_k, 0, {"ab", "", ""}, 4, 3});

        // So do blocks running out past the first 64 or 128 bytes, a CR LF across byte 64 included.
        std::string const first_line(63, 'a'), crossing = first_line + "\r\nb\nc";
        tape_buffers_t short_lines(3, first_line.size());
        expect_equal(split_outcome_(backend, lines, crossing.data(), crossing.size(), short_lines.span()),
                     strings_outcome_t {sz_success_k, 0, {first_line, "", ""}, 65, 3});
        std::string const left(130, 'a'), right(130, 'b');
        for (split_verb_t const &verb : {comma, lines}) {
            std::string const cut = verb.delimiters.empty() ? "\r\n" : verb.delimiters;
            std::string const wide = left + cut + right + cut + "tail";
            tape_buffers_t wide_short_payload(3, left.size()), wide_short_offsets(1, wide.size());
            expect_equal(split_outcome_(backend, verb, wide.data(), wide.size(), wide_short_payload.span()),
                         strings_outcome_t {sz_success_k, 0, {left, "", ""}, 264, 3});
            expect_equal(split_outcome_(backend, verb, wide.data(), wide.size(), wide_short_offsets.span()),
                         strings_outcome_t {sz_success_k, 0, {left}, 0, 3});
            expect_equal(split_outcome_(backend, verb, wide.data(), wide.size(), measuring),
                         strings_outcome_t {sz_success_k, 0, {}, 0, 3});
        }
    }

    // A null parts word, a null offsets block or payload of nonzero bytes, the text inside either
    // block, and 32-bit offsets over `UINT32_MAX` bytes or more, ahead of any overlap, are refused
    // before anything is written.
    {
        tape_buffers_t tape(3, 8);
        sz_strings_span_t const span = tape.span();
        sz_size_t word = 7;
        expect_equal(split_call_(backend, comma, "a,b", 3, span, nullptr), sz_unexpected_dimensions_k);
        sz_strings_span_t offsetless = span, payloadless = span;
        offsetless.data.u32_tape.offsets = nullptr, payloadless.data.u32_tape.data = nullptr;
        expect_equal(split_outcome_(backend, comma, "a,b", 3, offsetless).status, sz_unexpected_dimensions_k);
        expect_equal(split_outcome_(backend, comma, "a,b", 3, payloadless).status, sz_unexpected_dimensions_k);
        expect_equal(split_outcome_(backend, comma, tape.payload.data() + 1, 3, span).status,
                     sz_unexpected_dimensions_k);
        sz_cptr_t const offsets_bytes = reinterpret_cast<sz_cptr_t>(tape.offsets.data());
        expect_equal(split_outcome_(backend, comma, offsets_bytes, 3, span).status, sz_unexpected_dimensions_k);
        if constexpr (sizeof(sz_size_t) == 8) {
            sz_strings_span_t beyond = span;
            beyond.payload_bytes = static_cast<sz_size_t>(0x100000000ull);
            expect_equal(split_call_(backend, comma, tape.payload.data() + 1, 3, beyond, &word), sz_overflow_risk_k);
        }
        expect_true(tape.payload == std::vector<char>(8, '#') && tape.offsets == std::vector<sz_u32_t>(4, 0xFFFFFFFFu));
        // A saturated last offset must exceed any 32-bit payload, so a payload of
        // `UINT32_MAX` is refused.
        tape_buffers_t widest(1, 1);
        sz_strings_span_t reach = widest.span();
        reach.payload_bytes = static_cast<sz_size_t>(0xFFFFFFFFull);
        expect_equal(split_call_(backend, comma, nullptr, 0, reach, &word), sz_overflow_risk_k);
        expect_equal(word, sz_size_t {7});
    }

    // `str.join` is one column between empty frames; rows of several columns read any layouts, and
    // no rows join into nothing.
    {
        strings_layouts_t const letters({"a", "bb"}), digits({"1", "22"});
        for (named_strings_t const &letters_layout : letters.all())
            for (named_strings_t const &digits_layout : digits.all())
                check_join_(backend, {letters_layout.view, digits_layout.view}, 2, {"(", ",", ")"}, ";",
                            "(a,1);(bb,22)");
        check_join_(backend, {letters.u32_tape()}, 2, {"", ""}, ", ", "a, bb");
        check_join_(backend, {}, 2, {"x"}, "-", "x-x");
        check_join_(backend, {letters.u32_tape()}, 0, {"[", "]"}, ",", "");
    }

    // Lengths only measured, never read, overflow in the frames, in every row, and between rows.
    {
        strings_layouts_t const letters({"a", "bb", "c", "d"});
        sz_strings_view_t const column = letters.u32_tape();
        sz_size_t const half = (std::numeric_limits<sz_size_t>::max)() / 2 + 1, length_before = 7;
        sz_string_view_t const halves[2] = {{nullptr, half}, {nullptr, half}};
        sz_string_view_t const quarters[2] = {{nullptr, half / 2}, {nullptr, 0}};
        sz_string_view_t const empties[2] = {{nullptr, 0}, {nullptr, 0}};
        sz_size_t length = length_before;
        expect_equal(backend.join(&column, 1, 4, halves, {nullptr, 0}, nullptr, &length, nullptr), sz_bad_alloc_k);
        expect_equal(backend.join(&column, 1, 4, quarters, {nullptr, 0}, nullptr, &length, nullptr), sz_bad_alloc_k);
        expect_equal(backend.join(&column, 1, 4, empties, {nullptr, half}, nullptr, &length, nullptr), sz_bad_alloc_k);
        expect_equal(length, length_before);
    }
}

/** Demands that one backend split random texts and join random columns as the oracles do: texts of
 *  dense delimiters, of sparse ones in long words, and of every line break, short and long lines,
 *  CR LF and ill-formed bytes among them, into every kind of span, and columns of any layouts and
 *  frames across the blocks of 64 rows. */
inline void check_strings_split_equivalence_(split_mix_generator_t &generator, strings_backend_t const &candidate) {
    std::vector<std::string> const dense = alphabet_characters("ab ,;\t\n\r\xff");
    std::vector<std::string> sparse(40, "x");
    for (char const *rare : {" ", ",", "\n", "\xff"}) sparse.push_back(rare);
    std::vector<std::string> const breaks {"a",
                                           "b",
                                           " ",
                                           "\n",
                                           "\r",
                                           "\r\n",
                                           "\v",
                                           "\f",
                                           "\x1c",
                                           "\x1d",
                                           "\x1e",
                                           "\x1f",
                                           "\xC2\x85",
                                           "\x85",
                                           "\xC2",
                                           "\xE2\x80\xA8",
                                           "\xE2\x80\xA9",
                                           "\xE2\x80",
                                           "\xE2\x80\xAA",
                                           "\xC3\xA9",
                                           "\xE2\x80\x9C",
                                           "words in a longer line"};
    std::vector<std::string> const *const alphabets[] = {&dense, &sparse, &breaks};
    std::vector<split_verb_t> const verbs = split_verbs_();
    std::uniform_int_distribution<std::size_t> length_distribution(0, 300);
    for (std::size_t iteration = 0; iteration != scaled_iterations(20); ++iteration)
        for (std::vector<std::string> const *characters : alphabets) {
            std::size_t const length = length_distribution(generator);
            std::string const text = random_string(generator, length == 300 ? 3000 : length, *characters);
            for (split_verb_t const &verb : verbs) check_split_spans_(candidate, verb, text);
        }

    std::vector<std::string> const cells = alphabet_characters("ab,\"\n \xC3\xA9");
    std::uniform_int_distribution<std::size_t> columns_distribution(0, 3), rows_distribution(0, 150),
        cell_distribution(0, 12), frame_distribution(0, 3), layout_distribution(0, 3);
    for (std::size_t iteration = 0; iteration != scaled_iterations(30); ++iteration) {
        // The widest draws take 17 columns and frames, past the slots a backend keeps in registers.
        std::size_t const drawn_columns = columns_distribution(generator), rows = rows_distribution(generator);
        std::size_t const columns_count = drawn_columns == 3 ? 17 : drawn_columns;
        std::vector<std::vector<std::string>> columns(columns_count, std::vector<std::string>(rows));
        std::vector<std::optional<strings_layouts_t>> layouts(columns_count);
        std::vector<sz_strings_view_t> views;
        for (std::size_t column = 0; column != columns_count; ++column) {
            for (std::string &cell : columns[column]) {
                std::size_t const cell_length = cell_distribution(generator);
                cell = random_string(generator, cell_length == 12 ? 100 : cell_length, cells);
            }
            layouts[column].emplace(columns[column]);
            std::array<named_strings_t, 4> const named = layouts[column]->all();
            views.push_back(named[layout_distribution(generator)].view);
        }
        std::vector<std::string> frames(columns_count + 1);
        for (std::string &frame : frames) {
            std::size_t const frame_length = frame_distribution(generator);
            frame = random_string(generator, frame_length == 3 ? 17 : frame_length, cells);
        }
        std::string const between = random_string(generator, frame_distribution(generator), cells);
        check_join_(candidate, views, rows, frames, between, join_oracle_(columns, rows, frames, between));
    }
}

/** Feeds one backend's splits texts of every length a vector ladder switches at, ending where
 *  their heap blocks do, into exact and bound tapes, and at every cache-line offset into borrowed
 *  blocks of exactly the sizes written between canaries; then every line break across every lane
 *  of the first blocks of 16 and 64 bytes. */
inline void check_strings_split_safety_(strings_backend_t const &backend) {
    std::vector<split_verb_t> const verbs = split_verbs_();
    std::string const pattern = "ab ,;\r\n\xC2\x85 \xE2\x80\xA8x\xff\t\x1c";
    for (sz_size_t const length : span_over(backend_ladder_lengths_)) {
        std::string text;
        for (std::size_t index = 0; index != length; ++index) text.push_back(pattern[index % pattern.size()]);
        std::vector<char> const exact(text.begin(), text.end());
        for (split_verb_t const &verb : verbs) {
            std::vector<std::string> const expected = split_oracle_(verb, text);
            check_split_spans_(backend, verb, {exact.data(), exact.size()});
            std::size_t payload_bytes = 0;
            for (std::string const &part : expected) payload_bytes += part.size();
            for_each_cacheline_offset_(text.size(), [&](sz_ptr_t data, std::size_t) {
                std::memcpy(data, text.data(), text.size());
                with_guarded_span_(expected.size(), payload_bytes, [&](sz_strings_span_t &borrowed) {
                    if (split_outcome_(backend, verb, data, text.size(), borrowed).strings == expected) return;
                    fail_backend_(backend.name, fmt::format("{} of {} bytes into borrowed blocks differs",
                                                            split_verb_name_(verb), text.size()));
                });
            });
        }
    }

    // Every break, ending the text or followed by more of it, across the lanes of the first blocks.
    for (char const *line_break : {"\n", "\r", "\r\n", "\x1e", "\xC2\x85", "\xE2\x80\xA8", "\xE2\x80\xA9"})
        for (std::size_t position = 0; position != 140; ++position)
            for (bool const ends : {true, false}) {
                std::string text(position, 'x');
                text += line_break;
                if (!ends) text += std::string(150 - position, 'y');
                std::vector<char> const exact(text.begin(), text.end());
                for (split_verb_t const &verb : {split_verb_t {sz_kernel_strings_split_lines_k},
                                                 split_verb_t {sz_kernel_strings_split_k, sz_split_runs_k, "\r\n"}})
                    if (split_exact_(backend, verb, {exact.data(), exact.size()}, sz_strings_u32_tape_k).strings !=
                        split_oracle_(verb, text))
                        fail_backend_(backend.name,
                                      fmt::format("{} misread a break at byte {}", split_verb_name_(verb), position));
            }
}

/** Holds one strings backend to known answers: every escape kind both ways, by the RFC 8259, 4180
 *  and 3986 rules and the HTML and terminal ones, the first malformed string, gathering from every
 *  layout and in place, rows, a lookup, and every normalization form. */
inline void check_strings_unit_(strings_backend_t const &backend) {
    using strings_t = std::vector<std::string>;
    auto const malformed_at = [](sz_size_t index, strings_t const &kept = {""}) {
        return strings_outcome_t {sz_invalid_utf8_k, index, kept};
    };
    auto const unescaped = [&](sz_escape_kind_t kind, strings_t const &strings) {
        strings_layouts_t const layouts(strings);
        return strings_bounded_(backend, {sz_kernel_strings_unescape_k, kind}, layouts.u32_tape(), nullptr,
                                strings.size());
    };
    auto const decoded = [&](sz_escape_kind_t kind, strings_t const &strings) {
        strings_outcome_t const outcome = unescaped(kind, strings);
        expect_true(outcome.status == sz_success_k && outcome.malformed_index == strings.size());
        return outcome.strings;
    };
    auto const escaped = [&](sz_escape_kind_t kind, strings_t const &strings) {
        strings_layouts_t const layouts(strings);
        strings_outcome_t const outcome = strings_bounded_(backend, {sz_kernel_strings_escape_k, kind},
                                                           layouts.u32_tape(), nullptr, strings.size());
        expect_equal(outcome.status, sz_success_k);
        return outcome.strings;
    };
    auto const normalized = [&](sz_normal_form_t form, strings_t const &strings) {
        strings_layouts_t const layouts(strings);
        strings_outcome_t const outcome = strings_bounded_(backend, {sz_kernel_strings_normalize_k, {}, form},
                                                           layouts.u32_tape(), nullptr, strings.size());
        expect_equal(outcome.status, sz_success_k);
        return outcome.strings;
    };

    // RFC 8259: two-character escapes where they exist, lowercase `\u00XX` for the other controls,
    // every other byte verbatim, DEL and UTF-8 included. Decoding takes `\/`, either hex case and
    // surrogate pairs, refusing lone or reversed surrogates, unknown letters and short escapes.
    expect_equal(escaped(sz_escape_json_k, {"a\"b\\c\n\x1f", "\b\f\r\t", std::string(1, '\0'), "/\x7f\xC3\xA9", ""}),
                 strings_t({R"(a\"b\\c\n\u001f)", R"(\b\f\r\t)", R"(\u0000)", "/\x7f\xC3\xA9", ""}));
    expect_equal(decoded(sz_escape_json_k, {R"(a\"b\\c\/\n\u001F)", "\\u00e9\\u00E9", "\\ud83d\\ude00", "\xC3\xA9"}),
                 strings_t({"a\"b\\c/\n\x1f", "\xC3\xA9\xC3\xA9", "\xF0\x9F\x98\x80", "\xC3\xA9"}));
    for (char const *text :
         {R"(\ud83d)", "\\ud83d\\u0041", R"(\ude00\ud83d)", R"(\q)", R"(\u12)", R"(\u12g4)", R"(abc\)"})
        expect_equal(unescaped(sz_escape_json_k, {text}), malformed_at(0));

    // Python's `json.dumps` default: non-ASCII codepoints as `\uXXXX`, a surrogate pair past the
    // Basic Multilingual Plane, and a U+FFFD escape per byte that starts no well-formed sequence.
    expect_equal(escaped(sz_escape_json_ascii_k, {"\xC3\xA9\xF0\x9F\x98\x80", "\xE2\x82\xAC\"\x1f"}),
                 strings_t({"\\u00e9\\ud83d\\ude00", "\\u20ac\\\"\\u001f"}));

    // DEL as well, since Python escapes every character outside printable ASCII, while plain JSON
    // keeps it as it is, like Python's `ensure_ascii=False`, as the RFC 8259 case above shows.
    expect_equal(escaped(sz_escape_json_ascii_k, {"\x7f", "a\x7fz"}), strings_t({"\\u007f", "a\\u007fz"}));
    expect_equal(decoded(sz_escape_json_ascii_k, {"\\u007f"}), strings_t {"\x7f"});
    expect_equal(escaped(sz_escape_json_ascii_k, {"a\xFFz", "\xC0\x80", "\xED\xA0\x80", "\xF0\x9F\x98"}),
                 strings_t({"a\\ufffdz", "\\ufffd\\ufffd", "\\ufffd\\ufffd\\ufffd", "\\ufffd\\ufffd\\ufffd"}));
    expect_equal(decoded(sz_escape_json_ascii_k, {"\\u00e9\\ud83d\\ude00"}), strings_t {"\xC3\xA9\xF0\x9F\x98\x80"});
    expect_equal(unescaped(sz_escape_json_ascii_k, {R"(\ud83d)"}), malformed_at(0));

    // Two lowercase digits per byte out, either case in, and nothing but whole digit pairs.
    std::string const bytes("\x00\xffZz", 4);
    expect_equal(escaped(sz_escape_hex_k, {bytes, ""}), strings_t({"00ff5a7a", ""}));
    expect_equal(decoded(sz_escape_hex_k, {"00FF5A7A", "00ff5a7a"}), strings_t({bytes, bytes}));
    for (char const *text : {"abc", "0g"}) expect_equal(unescaped(sz_escape_hex_k, {text}), malformed_at(0));

    // The five markup characters out; the five entities, `&apos;` and numeric references in, with
    // U+FFFD for zero, surrogates and anything past U+10FFFF, and every other `&` kept as it is.
    expect_equal(escaped(sz_escape_html_k, {R"(<a href="x">'&'</a>)"}),
                 strings_t {"&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;"});
    expect_equal(decoded(sz_escape_html_k, {"&amp;&lt;&gt;&quot;&apos;&#39;", "&#x1F600;&#X1f600;&#128512;",
                                            "&#0;&#xD800;&#x110000;&#4294967361;", "AT&T &nope; &#; &#x; &#65"}),
                 strings_t({R"(&<>"'')", "\xF0\x9F\x98\x80\xF0\x9F\x98\x80\xF0\x9F\x98\x80",
                            "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", "AT&T &nope; &#; &#x; &#65"}));

    // RFC 3986: everything but `A-Z a-z 0-9 - . _ ~` as uppercase `%XX`, either case in, `+` kept.
    expect_equal(escaped(sz_escape_url_k, {"a b/c~d-e.f_g", "\xC3\xA9"}), strings_t({"a%20b%2Fc~d-e.f_g", "%C3%A9"}));
    expect_equal(decoded(sz_escape_url_k, {"%2f%2F", "a+b", "%C3%a9"}), strings_t({"//", "a+b", "\xC3\xA9"}));
    for (char const *text : {"%", "%2", "%zz", "a%2"})
        expect_equal(unescaped(sz_escape_url_k, {text}), malformed_at(0));

    // Terminals: three short forms, `\xHH` for other controls, DEL and ill-formed bytes, `\uXXXX`
    // for C1 controls and the bidirectional overrides of Trojan Source, U+202F and U+206A kept.
    expect_equal(
        escaped(sz_escape_console_k, {"\n\t\r\\\"", "\x1b[31m", "\x7f\x08", std::string(1, '\0'), "\xff\xC0\x80"}),
        strings_t({R"(\n\t\r\\\")", R"(\x1b[31m)", R"(\x7f\x08)", R"(\x00)", R"(\xff\xc0\x80)"}));
    expect_equal(escaped(sz_escape_console_k, {"\xE2\x80\xAExyz", "\xE2\x81\xA6\xE2\x81\xA9",
                                               "\xC2\x80\xC2\x85\xC2\x9F", "\xE2\x80\xAF\xE2\x81\xAA\xC2\xA0\xC3\xA9"}),
                 strings_t({"\\u202exyz", "\\u2066\\u2069", "\\u0080\\u0085\\u009f",
                            "\xE2\x80\xAF\xE2\x81\xAA\xC2\xA0\xC3\xA9"}));
    expect_equal(decoded(sz_escape_console_k, {R"(\n\t\r\\\")", R"(\x1b[31m\xff)", "\\u202e\\u0085"}),
                 strings_t({"\n\t\r\\\"", "\x1b[31m\xff", "\xE2\x80\xAE\xC2\x85"}));
    for (char const *text : {R"(\q)", R"(\x4)", R"(\ud800)", R"(abc\)"})
        expect_equal(unescaped(sz_escape_console_k, {text}), malformed_at(0));

    // RFC 4180: quoted only around a comma, a quote, CR or LF, with inner quotes doubled.
    expect_equal(escaped(sz_escape_csv_k, {"a,b", R"(a"b)", "a\nb", "a\rb", "plain", "", " x "}),
                 strings_t({R"("a,b")", R"("a""b")", "\"a\nb\"", "\"a\rb\"", "plain", "", " x "}));
    expect_equal(decoded(sz_escape_csv_k, {R"("a,b")", R"("a""b")", "plain", R"("")", R"(a"b)"}),
                 strings_t({"a,b", R"(a"b)", "plain", "", R"(a"b)"}));
    for (char const *text : {R"(")", R"("open)", R"("a"b")"})
        expect_equal(unescaped(sz_escape_csv_k, {text}), malformed_at(0));

    // Unescaping keeps the strings before the first malformed one, empties it and every later
    // one, and names it by its place in the output, which an order can move from its input place.
    expect_equal(unescaped(sz_escape_json_k, {R"(ok\n)", "\\u00e9", R"(bad\q)", "never"}),
                 malformed_at(2, {"ok\n", "\xC3\xA9", "", ""}));
    expect_equal(unescaped(sz_escape_hex_k, {"00", "0", "zz"}), malformed_at(1, {std::string(1, '\0'), "", ""}));
    {
        strings_layouts_t const layouts({R"(\q)", "ok"});
        sz_size_t const order[] = {1, 1, 0, 1};
        expect_equal(
            strings_bounded_(backend, {sz_kernel_strings_unescape_k, sz_escape_json_k}, layouts.u32_tape(), order, 4),
            malformed_at(2, {"ok", "ok", "", ""}));
    }
    // A malformed string writes none of the bytes it decodes before its bad sequence, as a device.
    {
        struct malformed_escape_t {
            sz_escape_kind_t kind;
            char const *text;
        } const late_malformed[] = {
            {sz_escape_json_k, R"(a\nb\q)"},    {sz_escape_hex_k, "41zz"},        {sz_escape_url_k, "a%41%2"},
            {sz_escape_console_k, R"(a\nb\q)"}, {sz_escape_csv_k, R"("a""b"c")"},
        };
        for (malformed_escape_t const &late : late_malformed) {
            strings_layouts_t const layouts({"", late.text});
            tape_buffers_t tape(2, 64);
            sz_size_t reports[2];
            expect_equal(strings_outcome_(backend, {sz_kernel_strings_unescape_k, late.kind}, layouts.u32_tape(),
                                          nullptr, 2, tape.span(), reports),
                         malformed_at(1, {"", ""}));
            expect_true(std::all_of(tape.payload.begin(), tape.payload.end(), [](char byte) { return byte == '#'; }));
        }
    }

    // An all-empty tape may hold no payload block, which no tier offsets.
    {
        sz_u32_t const offsets[] = {0, 0};
        sz_strings_view_t const empty = strings_view_t(nullptr, offsets, 1).raw;
        tape_buffers_t tape(1, 8);
        sz_size_t reports[2];
        expect_equal(strings_outcome_(backend, {sz_kernel_strings_escape_k, sz_escape_url_k}, empty, nullptr, 1,
                                      tape.span(), reports),
                     strings_outcome_t {sz_success_k, 0, {""}, 0});
        expect_equal(strings_outcome_(backend, {sz_kernel_strings_unescape_k, sz_escape_url_k}, empty, nullptr, 1,
                                      tape.span(), reports),
                     strings_outcome_t {sz_success_k, 1, {""}, 0});
    }

    // Gathering reads every layout alike, and an order picks, repeats and skips strings.
    strings_t const fruits {"apple", "", "cherry", "kiwi"};
    strings_layouts_t const fruit_layouts(fruits);
    {
        sz_size_t const order[] = {3, 1, 3, 0};
        for (named_strings_t const &layout : fruit_layouts.all()) {
            strings_verb_t const verb {sz_kernel_strings_to_tape_k};
            expect_equal(strings_bounded_(backend, verb, layout.view, nullptr, 4).strings, fruits);
            expect_equal(strings_bounded_(backend, verb, layout.view, order, 4).strings,
                         strings_t({"kiwi", "", "kiwi", "apple"}));
            expect_equal(strings_bounded_(backend, verb, layout.view, nullptr, 2).strings, strings_t({"apple", ""}));
        }
    }

    // A payload too short still gets every offset, the last naming the bytes all need, and the
    // bytes of the strings ending within it; too few offsets, a missing malformed index, a tape the
    // input shares, 32-bit offsets over a payload of `UINT32_MAX` bytes or more, and a misaligned
    // workspace are refused before anything is written.
    {
        sz_size_t reports[2];
        tape_buffers_t short_payload(4, 10), short_offsets(3, 15), exact(4, 15);
        strings_verb_t const verb {sz_kernel_strings_to_tape_k};
        sz_strings_view_t const view = fruit_layouts.u32_tape();
        expect_equal(strings_outcome_(backend, verb, view, nullptr, 4, short_payload.span(), reports),
                     strings_outcome_t {sz_success_k, 0, {"apple", "", "", ""}, 15});
        expect_equal(strings_outcome_(backend, verb, view, nullptr, 4, exact.span(), reports),
                     strings_outcome_t {sz_success_k, 0, fruits, 0});
        expect_true(short_payload.offsets == exact.offsets);
        expect_equal(strings_outcome_(backend, verb, view, nullptr, 4, short_offsets.span(), reports).status,
                     sz_unexpected_dimensions_k);
        sz_strings_span_t const tape = exact.span();
        sz_size_t malformed_index = 0;
        expect_equal(backend.unescape(&view, nullptr, 4, sz_escape_json_k, &tape, nullptr, nullptr, 0, nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(
            backend.unescape(&view, nullptr, 4, sz_escape_json_k, &tape, &malformed_index, nullptr, 0, nullptr),
            sz_success_k);
        // A saturated last offset must exceed any 32-bit payload, so a payload of
        // `UINT32_MAX` is refused.
        sz_strings_span_t beyond = tape;
        beyond.payload_bytes = static_cast<sz_size_t>(0xFFFFFFFFu);
        expect_equal(backend.to_tape(&view, nullptr, 4, &beyond, nullptr, 0, nullptr), sz_overflow_risk_k);
        alignas(sz_default_alignment_k) char scratch[2 * sz_default_alignment_k];
        for (strings_verb_t const each : strings_verbs_())
            expect_equal(
                strings_outcome_(backend, each, view, nullptr, 4, tape, reports, scratch + 1, sz_default_alignment_k)
                    .status,
                sz_misaligned_k);
        sz_strings_view_t own;
        sz_strings_from_span(&tape, &own);
        for (strings_verb_t const each : strings_verbs_()) {
            sz_size_t const order[] = {0, 1, 2, 3};
            if (each.kernel != sz_kernel_strings_lookup_k)
                expect_equal(strings_outcome_(backend, each, own, nullptr, 4, tape, reports).status,
                             sz_unexpected_dimensions_k);
            expect_equal(strings_outcome_(backend, each, own, order, 4, tape, reports).status,
                         sz_unexpected_dimensions_k);
        }
    }

    // Rows truncate at their width and pad with NUL bytes, leave the gap to the stride alone, and
    // report the longest string before truncation.
    {
        strings_layouts_t const layouts({"abc", "abcdef", ""});
        sz_size_t const order[] = {2, 0};
        for (named_strings_t const &layout : layouts.all()) {
            char buffer[18];
            sz_strings_rows_t const rows {buffer, 6, 4};
            sz_size_t longest = 0;
            std::memset(buffer, '.', sizeof(buffer));
            expect_equal(backend.to_rows(&layout.view, nullptr, 3, &rows, &longest, nullptr), sz_success_k);
            expect_equal(std::string_view(buffer, 18), std::string_view("abc\0..abcd..\0\0\0\0..", 18));
            expect_equal(longest, 6);
            std::memset(buffer, '.', sizeof(buffer));
            expect_equal(backend.to_rows(&layout.view, order, 2, &rows, &longest, nullptr), sz_success_k);
            expect_equal(std::string_view(buffer, 18), std::string_view("\0\0\0\0..abc\0........", 18));
            expect_equal(longest, 3);
            expect_equal(backend.to_rows(&layout.view, nullptr, 0, &rows, &longest, nullptr), sz_success_k);
            expect_equal(longest, 0);
        }
    }

    // An upper-casing table built here, so the answer has an external ground truth, maps every
    // layout alike, and maps a span in place, keeping its blocks and offsets.
    {
        char upper_table[256];
        for (sz_size_t byte_value = 0; byte_value != 256; ++byte_value) {
            char const character = (char)(unsigned char)byte_value;
            upper_table[byte_value] = (character >= 'a' && character <= 'z') ? (char)(character - 'a' + 'A')
                                                                             : character;
        }
        strings_t const greeting {"Hello,", "dear", "World!", ""};
        strings_t const shouted {"HELLO,", "DEAR", "WORLD!", ""};
        strings_layouts_t const layouts(greeting);
        for (named_strings_t const &layout : layouts.all()) {
            tape_buffers_t tape(4, 16);
            sz_strings_span_t const span = tape.span();
            expect_equal(backend.lookup(&layout.view, nullptr, 4, upper_table, &span, nullptr, 0, nullptr),
                         sz_success_k);
            expect_equal(strings_in_(span), shouted);
        }
        tape_buffers_t tape(4, 16);
        std::memcpy(tape.payload.data(), "Hello,dearWorld!", 16);
        tape.offsets = {0, 6, 10, 16, 16};
        sz_strings_span_t const span = tape.span();
        sz_strings_view_t own;
        sz_strings_from_span(&span, &own);
        expect_equal(backend.lookup(&own, nullptr, 4, upper_table, &span, nullptr, 0, nullptr), sz_success_k);
        expect_equal(strings_in_(span), shouted);

        // One string at a time, as bindings map a buffer: in place, and into a borrowed span of its
        // size, from empty through lengths on both sides of every vector width.
        for (sz_size_t const length : {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129}) {
            std::string text(length, '\0'), expected(length, '\0'), mapped(length, '\0');
            for (sz_size_t index = 0; index != length; ++index) {
                text[index] = "Hello, dear World!"[index % 18];
                expected[index] = upper_table[(unsigned char)text[index]];
            }
            sz_u32_t const source_offsets[2] = {0, (sz_u32_t)length};
            sz_u32_t target_offsets[2] = {0, (sz_u32_t)length};
            sz_strings_view_t const source = strings_tape_over_(text.data(), source_offsets);
            sz_strings_span_t borrowed {};
            borrowed.layout = sz_strings_u32_tape_k, borrowed.count = 1, borrowed.payload_bytes = length;
            borrowed.data.u32_tape.data = mapped.data(), borrowed.data.u32_tape.offsets = target_offsets;
            expect_equal(backend.lookup(&source, nullptr, 1, upper_table, &borrowed, nullptr, 0, nullptr),
                         sz_success_k);
            expect_equal(mapped, expected);
            borrowed.data.u32_tape.data = text.data();
            sz_strings_from_span(&borrowed, &own);
            expect_equal(backend.lookup(&own, nullptr, 1, upper_table, &borrowed, nullptr, 0, nullptr), sz_success_k);
            expect_equal(text, expected);
            target_offsets[0] = (sz_u32_t)length, target_offsets[1] = 0;
            expect_equal(backend.lookup(&own, nullptr, 1, upper_table, &borrowed, nullptr, 0, nullptr), sz_success_k);
            expect_equal(text, expected);
        }
    }

    // UAX #15: NFD and NFKD split precomposed letters and Hangul syllables, NFC and NFKC put them
    // back together, and only the compatibility forms rewrite ligatures and fractions.
    expect_equal(normalized(sz_normal_form_nfd_k, {"\xC3\xA9", "", "\xEA\xB0\x80", "\xEF\xAC\x81"}),
                 strings_t({"e\xCC\x81", "", "\xE1\x84\x80\xE1\x85\xA1", "\xEF\xAC\x81"}));
    expect_equal(normalized(sz_normal_form_nfc_k, {"e\xCC\x81", "\xE1\x84\x80\xE1\x85\xA1", "", "\xE2\x84\xAB"}),
                 strings_t({"\xC3\xA9", "\xEA\xB0\x80", "", "\xC3\x85"}));
    expect_equal(normalized(sz_normal_form_nfkd_k, {"\xEF\xAC\x81", "\xC2\xBD", ""}),
                 strings_t({"fi", "1\xE2\x81\x84\x32", ""}));
    expect_equal(normalized(sz_normal_form_nfkc_k, {"", "\xEF\xAC\x81\xC3\xA9", "\xC2\xBD"}),
                 strings_t({"", "fi\xC3\xA9", "1\xE2\x81\x84\x32"}));

    // NFKC_Casefold also folds case and drops default ignorables, the U+00AD between J and its
    // caron too, so the two still compose into U+01F0, and ignorables alone into nothing. Bytes
    // starting no codepoint stay barriers, keeping an ignorable whose loss would fuse them.
    expect_equal(
        normalized(sz_normal_form_nfkc_casefold_k,
                   {"J\xC2\xAD\xCC\x8C", "\xC2\xAD\xE2\x80\x8B\xEF\xBB\xBF", "",
                    "Gro\xC3\x9F \xEF\xAC\x81 \xE2\x84\xAB", "\xC3\xEF\xB8\x8F\x80", "\xE2\x82\xE2\x80\x8B\x80"}),
        strings_t({"\xC7\xB0", "", "", "gross fi \xC3\xA5", "\xC3\xEF\xB8\x8F\x80", "\xE2\x82\xE2\x80\x8B\x80"}));
    expect_equal(normalized(sz_normal_form_nfkc_casefold_k, {"\xC2\xAD", "", "\xE2\x80\x8B"}), strings_t({"", "", ""}));

    if (backend.split) check_strings_split_unit_(backend);
}

/** Writes @p strings into rows of widths around a vector's through @p candidate and serial, from
 *  every layout and through @p order, demanding the same bytes, stride gaps and longest length. */
inline void check_strings_rows_equivalence_(strings_backend_t const &candidate, std::vector<std::string> const &strings,
                                            std::vector<sz_size_t> const &order) {
    strings_layouts_t const layouts(strings);
    sz_size_t const *const selections[] = {nullptr, order.data()};
    sz_size_t const widths[] = {0, 1, 7, 16, 33, 64};
    for (named_strings_t const &layout : layouts.all())
        for (sz_size_t const *selection : selections)
            for (sz_size_t const width : widths) {
                sz_size_t const count = selection ? order.size() : strings.size(), stride = width + 3;
                std::vector<char> expected(count * stride, '#'), written = expected;
                sz_strings_rows_t const expected_rows {expected.data(), stride, width};
                sz_strings_rows_t const written_rows {written.data(), stride, width};
                sz_size_t expected_longest = 0, written_longest = 0;
                expect_equal(sz_strings_to_rows_serial(&layout.view, selection, count, &expected_rows,
                                                       &expected_longest, nullptr),
                             sz_success_k);
                expect_equal(
                    candidate.to_rows(&layout.view, selection, count, &written_rows, &written_longest, nullptr),
                    sz_success_k);
                if (written != expected || written_longest != expected_longest)
                    fail_backend_(candidate.name, fmt::format("rows {} wide from {} {} differ from serial", width,
                                                              layout.name, selection ? "reordered" : "in order"));
            }
}

/**
 *  @brief Runs one verb of @p candidate and of serial over @p strings from every layout, in order
 *      and through @p order, into tapes of every capacity, demanding the same outcome from both.
 *
 *  The payload capacities are the most the verb may need, exactly what it needs, and half that, so
 *  only a prefix of whole strings fits; normalizing gets scratch for its longest string. A tape
 *  the input views is refused, apart from a lookup mapping it in place.
 *  Normalizing must also match each string normalized alone, and normalizing again change nothing.
 */
inline void check_strings_verb_equivalence_(strings_backend_t const &candidate, strings_verb_t verb,
                                            std::vector<std::string> const &strings,
                                            std::vector<sz_size_t> const &order) {
    strings_backend_t const serial = strings_serial_backend_();
    strings_layouts_t const layouts(strings);
    sz_size_t const *const selections[] = {nullptr, order.data()};
    bool const normalizes = verb.kernel == sz_kernel_strings_normalize_k;
    for (sz_size_t const *selection : selections) {
        sz_size_t const count = selection ? order.size() : strings.size();
        strings_outcome_t const expected = strings_bounded_(serial, verb, layouts.u32_tape(), selection, count);
        auto const demand = [&](char const *layout, sz_size_t capacity, strings_outcome_t const &outcome,
                                strings_outcome_t const &reference) {
            if (outcome == reference) return;
            fmt::println(stderr, "{} from {} {} into {} payload bytes: {} instead of {}", strings_verb_name_(verb),
                         layout, selection ? "reordered" : "in order", capacity, outcome, reference);
            fail_backend_(candidate.name, "a strings kernel disagreed with serial");
        };

        if (normalizes) {
            std::vector<std::string> selected;
            for (sz_size_t position = 0; position != count; ++position)
                selected.push_back(strings[selection ? selection[position] : position]);
            if (expected.strings != normalized_alone_(selected, verb.form))
                fail_backend_(serial.name, "a normalized collection differs from its strings normalized alone");
            strings_layouts_t const normalized(expected.strings);
            demand("its own output", 0, strings_bounded_(candidate, verb, normalized.u32_tape(), nullptr, count),
                   expected);
        }

        std::vector<sz_size_t> const lengths = strings_lengths_(layouts.u32_tape(), selection, count);
        sz_size_t const longest = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
        heap_vector<char> scratch = filled_vector(
            normalizes ? sz_utf8_normalize_target_capacity(longest, verb.form) : 0, {}, heap_allocator_<char>());
        sz_size_t needed = 0;
        for (std::string const &string : expected.strings) needed += string.size();
        sz_size_t const bound = strings_bound_(verb, count,
                                               std::accumulate(lengths.begin(), lengths.end(), sz_size_t {0}));
        for (named_strings_t const &layout : layouts.all())
            for (sz_size_t const capacity : {bound, needed, needed / 2}) {
                sz_size_t reports[2];
                tape_buffers_t serial_tape(count, capacity), candidate_tape(count, capacity);
                strings_outcome_t const reference = strings_outcome_(serial, verb, layout.view, selection, count,
                                                                     serial_tape.span(), reports, scratch.data(),
                                                                     scratch.size());
                demand(layout.name, capacity,
                       strings_outcome_(candidate, verb, layout.view, selection, count, candidate_tape.span(), reports,
                                        scratch.data(), scratch.size()),
                       reference);
                if (candidate_tape.payload != serial_tape.payload)
                    fail_backend_(candidate.name, "a strings kernel wrote other payload bytes than serial");
            }

        tape_buffers_t aliased(strings.size(), std::accumulate(strings.begin(), strings.end(), std::size_t {0},
                                                               [](std::size_t sum, std::string const &string) {
                                                                   return sum + string.size();
                                                               }));
        for (std::size_t index = 0, offset = 0; index != strings.size(); ++index) {
            aliased.offsets[index] = static_cast<sz_u32_t>(offset);
            std::copy(strings[index].begin(), strings[index].end(), aliased.payload.begin() + offset);
            offset += strings[index].size();
            aliased.offsets[index + 1] = static_cast<sz_u32_t>(offset);
        }
        if (strings.empty()) aliased.offsets[0] = 0;
        sz_strings_span_t const own_span = aliased.span();
        sz_strings_view_t own;
        sz_strings_from_span(&own_span, &own);
        sz_size_t reports[2];
        bool const in_place = verb.kernel == sz_kernel_strings_lookup_k && !selection;
        strings_outcome_t const outcome = strings_outcome_(candidate, verb, own, selection, count, own_span, reports);
        if (in_place) demand("the tape it writes", own_span.payload_bytes, outcome, expected);
        else expect_equal(outcome.status, sz_unexpected_dimensions_k);
    }
}

/**
 *  @brief Demands that a @p candidate strings backend write what serial writes, over random strings
 *      of well-formed text, of escape-shaped ASCII, of arbitrary bytes, and of text to normalize.
 *
 *  Every verb runs through every layout and kind of span, as @c check_strings_verb_equivalence_
 *  does. Unescaping what the candidate escaped must give back the strings, unless JSON in ASCII
 *  replaced ill-formed bytes, and spoiling one escaped string must fail at that very string.
 */
inline void check_strings_equivalence_(split_mix_generator_t &generator, strings_backend_t const &candidate) {
    std::vector<std::string> text = alphabet_characters(
        "aZ09 ,;&#%+~-._/<>'\"\\\n\r\t\x01\x1f\x7f\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\xC2\x85\xE2\x80\xAE");
    text.push_back(std::string(1, '\0'));
    std::vector<std::string> const escapes = alphabet_characters("\\\"/ubfnrtxX%&#;0aAfF9dD8gq, ");
    std::vector<std::string> bytes(256);
    for (std::size_t value = 0; value != bytes.size(); ++value) bytes[value] = std::string(1, static_cast<char>(value));
    // Both cases, accents precomposed and combining in and out of canonical order, Hangul
    // syllables and jamo, ligatures, fractions and other compatibility forms, default ignorables,
    // and ill-formed bytes.
    std::vector<std::string> composing = alphabet_characters("aAeEjJsS ");
    for (char const *character :
         {"\xC3\xA9",     "\xC3\x89",     "\xCC\x81",     "\xCC\x96",     "\xCC\x8C",     "\xC3\x9F",
          "\xE1\xBA\x9E", "\xCE\xA3",     "\xEA\xB0\x80", "\xE1\x84\x80", "\xE1\x85\xA1", "\xE1\x86\xA8",
          "\xEF\xAC\x81", "\xC2\xBD",     "\xE2\x84\xAB", "\xE2\x84\xA6", "\xC2\xAD",     "\xE2\x80\x8B",
          "\xEF\xB8\x8F", "\xEF\xBB\xBF", "\xFF",         "\xC3",         "\x80",         "\xE2\x82"})
        composing.push_back(character);
    std::vector<std::string> const *const alphabets[] = {&text, &escapes, &bytes, &composing};

    // Up to 150 strings, crossing the blocks of 64 views kernels read, some empty and one in 41
    // long enough to cross every vector width.
    auto const random_strings = [&](std::vector<std::string> const &characters) {
        std::uniform_int_distribution<std::size_t> count_distribution(0, 150), length_distribution(0, 40);
        std::vector<std::string> strings(count_distribution(generator));
        for (std::string &string : strings) {
            std::size_t const length = length_distribution(generator);
            string = random_string(generator, length == 40 ? 300 : length, characters);
        }
        return strings;
    };
    // Up to twice as many indices as strings, repeating some and skipping others.
    auto const random_order = [&](std::size_t count) {
        std::vector<sz_size_t> order;
        if (!count) return order;
        std::uniform_int_distribution<std::size_t> length_distribution(1, 2 * count), index_distribution(0, count - 1);
        order.resize(length_distribution(generator));
        for (sz_size_t &index : order) index = index_distribution(generator);
        return order;
    };
    // A prefix that spoils any string escaped for a kind but HTML, which nothing spoils.
    auto const spoiling_prefix = [](sz_escape_kind_t kind) -> char const * {
        switch (kind) {
        case sz_escape_hex_k: return "g";
        case sz_escape_html_k: return "";
        case sz_escape_url_k: return "%g";
        case sz_escape_csv_k: return "\"";
        default: return "\\q";
        }
    };

    for (std::size_t iteration = 0; iteration != scaled_iterations(3); ++iteration)
        for (std::vector<std::string> const *characters : alphabets) {
            std::vector<std::string> const strings = random_strings(*characters);
            std::vector<sz_size_t> const order = random_order(strings.size());
            strings_layouts_t const layouts(strings);
            check_strings_rows_equivalence_(candidate, strings, order);
            check_strings_verb_equivalence_(candidate, {sz_kernel_strings_to_tape_k}, strings, order);
            check_strings_verb_equivalence_(candidate, {sz_kernel_strings_lookup_k}, strings, order);
            for (sz_normal_form_t const form : normal_forms_)
                check_strings_verb_equivalence_(candidate, {sz_kernel_strings_normalize_k, {}, form}, strings, order);
            for (sz_escape_kind_t const kind : escape_kinds_) {
                check_strings_verb_equivalence_(candidate, {sz_kernel_strings_escape_k, kind}, strings, order);
                check_strings_verb_equivalence_(candidate, {sz_kernel_strings_unescape_k, kind}, strings, order);

                strings_outcome_t const escaped = strings_bounded_(candidate, {sz_kernel_strings_escape_k, kind},
                                                                   layouts.u32_tape(), nullptr, strings.size());
                expect_equal(escaped.status, sz_success_k);
                strings_layouts_t const escaped_layouts(escaped.strings);
                strings_outcome_t const round_trip = strings_bounded_(candidate, {sz_kernel_strings_unescape_k, kind},
                                                                      escaped_layouts.u32_tape(), nullptr,
                                                                      strings.size());
                bool const replaces_bytes = kind == sz_escape_json_ascii_k &&
                                            (characters == &bytes || characters == &composing);
                if (round_trip.status != sz_success_k || (!replaces_bytes && round_trip.strings != strings))
                    fail_backend_(candidate.name, fmt::format("unescaping {} did not give back what escaping wrote",
                                                              escape_kind_name_(kind)));

                std::vector<std::string> spoiled = escaped.strings;
                if (spoiled.empty()) continue;
                std::size_t const spoiled_index = std::uniform_int_distribution<std::size_t>(
                    0, spoiled.size() - 1)(generator);
                spoiled[spoiled_index].insert(0, spoiling_prefix(kind));
                check_strings_verb_equivalence_(candidate, {sz_kernel_strings_unescape_k, kind}, spoiled, order);
            }
        }

    // Strings of every ladder length, each before an empty one, so their ends fall on and around
    // the 64-byte blocks that kernels step through to escape a whole tape at once, escaped, then
    // unescaped from what they escaped.
    std::vector<std::string> edges;
    for (sz_size_t const length : span_over(backend_ladder_lengths_))
        edges.push_back(random_string(generator, length, escapes)), edges.emplace_back();
    std::vector<sz_size_t> const edges_order = random_order(edges.size());
    strings_layouts_t const edges_layouts(edges);
    for (sz_escape_kind_t const kind : escape_kinds_) {
        check_strings_verb_equivalence_(candidate, {sz_kernel_strings_escape_k, kind}, edges, edges_order);
        strings_outcome_t const escaped = strings_bounded_(candidate, {sz_kernel_strings_escape_k, kind},
                                                           edges_layouts.u32_tape(), nullptr, edges.size());
        expect_equal(escaped.status, sz_success_k);
        check_strings_verb_equivalence_(candidate, {sz_kernel_strings_unescape_k, kind}, escaped.strings, edges_order);
    }
    if (candidate.split) check_strings_split_equivalence_(generator, candidate);
}

/** What @p verb reads: @p strings themselves, or those escaped for its kind by @p backend when it
 *  unescapes them. */
inline std::vector<std::string> strings_input_for_(strings_backend_t const &backend, strings_verb_t verb,
                                                   std::vector<std::string> const &strings) {
    if (verb.kernel != sz_kernel_strings_unescape_k) return strings;
    strings_layouts_t const layouts(strings);
    strings_outcome_t const escaped = strings_bounded_(backend, {sz_kernel_strings_escape_k, verb.kind},
                                                       layouts.u32_tape(), nullptr, strings.size());
    expect_equal(escaped.status, sz_success_k);
    return escaped.strings;
}

/** Converts nothing, from every layout and from a zeroed view of no blocks, and only empty strings,
 *  more than one block of 64 views of them, in every layout. */
inline void check_strings_empty_(strings_backend_t const &backend) {
    for (std::size_t const count : {(std::size_t)0, (std::size_t)70}) {
        strings_layouts_t const layouts {std::vector<std::string>(count)};
        for (strings_verb_t const verb : strings_verbs_())
            for (named_strings_t const &layout : layouts.all())
                expect_equal(strings_bounded_(backend, verb, layout.view, nullptr, count).status, sz_success_k);
    }
    sz_strings_view_t zeroed {};
    zeroed.layout = sz_strings_u32_tape_k;
    for (strings_verb_t const verb : strings_verbs_()) {
        tape_buffers_t tape(0, 0);
        sz_size_t reports[2];
        expect_equal(strings_outcome_(backend, verb, zeroed, nullptr, 0, tape.span(), reports),
                     strings_outcome_t {sz_success_k, 0, {}, 0});
    }
}

/** Converts @p text with @p verb from every input alignment into a tape of exactly the payload
 *  written, between canaries, with scratch for normalizing it. */
inline void check_strings_borrowed_exactly_(strings_backend_t const &backend, strings_verb_t verb,
                                            std::string const &text) {
    std::string const input = strings_input_for_(backend, verb, {text}).front();
    strings_layouts_t const layouts({input});
    strings_outcome_t const sizing = strings_bounded_(backend, verb, layouts.u32_tape(), nullptr, 1);
    expect_equal(sizing.status, sz_success_k);
    sz_size_t const payload_bytes = sizing.strings.front().size();
    heap_vector<char> scratch = filled_vector(sz_utf8_normalize_target_capacity(input.size(), verb.form), {},
                                              heap_allocator_<char>());
    sz_u32_t const input_offsets[2] = {0, static_cast<sz_u32_t>(input.size())};
    for_each_cacheline_offset_(input.size(), [&](sz_ptr_t data, std::size_t) {
        std::memcpy(data, input.data(), input.size());
        with_guarded_span_(1, payload_bytes, [&](sz_strings_span_t &borrowed) {
            sz_strings_view_t const source = strings_tape_over_(data, input_offsets);
            sz_size_t reports[2];
            strings_outcome_t const outcome = strings_outcome_(backend, verb, source, nullptr, 1, borrowed, reports,
                                                               scratch.data(), scratch.size());
            expect_true(outcome.status == sz_success_k && outcome.overflow == 0);
        });
    });
}

/** Maps one string of every ladder length in place at every offset within the default alignment, as
 *  bindings map a buffer, changing its bytes and none of the guard bytes on either side. */
inline void check_strings_lookup_in_place_(strings_backend_t const &backend) {
    char table[256];
    for (std::size_t index = 0; index != 256; ++index) table[index] = static_cast<char>(index ^ 0x5A);
    for (sz_size_t const length : span_over(backend_ladder_lengths_))
        with_guarded_buffer_(length + sz_default_alignment_k - 1, [&](sz_ptr_t buffer, std::size_t usable_length) {
            for (sz_size_t alignment = 0; alignment != sz_default_alignment_k; ++alignment) {
                std::memset(buffer, '#', usable_length);
                sz_ptr_t const data = buffer + alignment;
                for (sz_size_t index = 0; index != length; ++index) data[index] = static_cast<char>(index * 7);
                sz_u32_t offsets[2] = {0, static_cast<sz_u32_t>(length)};
                sz_strings_span_t span {};
                span.layout = sz_strings_u32_tape_k, span.count = 1, span.payload_bytes = length;
                span.data.u32_tape.data = data, span.data.u32_tape.offsets = offsets;
                sz_strings_view_t own;
                sz_strings_from_span(&span, &own);
                expect_equal(backend.lookup(&own, nullptr, 1, table, &span, nullptr, 0, nullptr), sz_success_k);
                for (sz_size_t index = 0; index != usable_length; ++index)
                    expect_equal(buffer[index], index < alignment || index >= alignment + length
                                                    ? '#'
                                                    : table[static_cast<sz_u8_t>((index - alignment) * 7)]);
            }
        });
}

/** Writes two copies of a string of every ladder length into rows a byte narrower and a byte wider,
 *  leaving the gaps between the rows untouched. */
inline void check_strings_rows_gaps_(strings_backend_t const &backend) {
    for (sz_size_t const length : span_over(backend_ladder_lengths_)) {
        strings_layouts_t const pair({std::string(length, 'r'), std::string(length, 'r')});
        sz_strings_view_t const view = pair.u32_tape();
        for (sz_size_t const width : {length - 1, length + 1})
            with_guarded_buffer_(width + 5 + width, [&](sz_ptr_t rows_data, std::size_t usable_length) {
                std::memset(rows_data, '#', usable_length);
                sz_strings_rows_t const rows {rows_data, width + 5, width};
                sz_size_t longest = 0;
                expect_equal(backend.to_rows(&view, nullptr, 2, &rows, &longest, nullptr), sz_success_k);
                for (sz_size_t gap = width; gap != width + 5; ++gap) expect_equal(rows_data[gap], '#');
            });
    }
}

/** Normalizes 400 combining marks out of canonical order, and a clean prefix before a dirty part
 *  over 256 bytes, as each does alone, into a tape of the bound and into one of exactly the payload
 *  written, between canaries, with scratch for the longest string. */
inline void check_strings_long_normalization_(strings_backend_t const &backend) {
    std::string marks = "a", dirty(64, 'x');
    for (std::size_t index = 0; index != 200; ++index) marks += "\xCC\x81\xCC\x96";
    for (std::size_t index = 0; index != 100; ++index) dirty += "e\xCC\x81";
    std::vector<std::string> const long_strings {marks, "", dirty};
    strings_layouts_t const layouts(long_strings);
    for (sz_normal_form_t const form : normal_forms_) {
        strings_verb_t const verb {sz_kernel_strings_normalize_k, {}, form};
        std::vector<std::string> const expected = normalized_alone_(long_strings, form);
        if (strings_bounded_(backend, verb, layouts.u32_tape(), nullptr, 3).strings != expected)
            fail_backend_(backend.name, fmt::format("long strings normalized to {} differ from each alone",
                                                    strings_verb_name_(verb)));

        std::size_t payload_bytes = 0;
        for (std::string const &string : expected) payload_bytes += string.size();
        heap_vector<char> scratch = filled_vector(sz_utf8_normalize_target_capacity(marks.size(), form), {},
                                                  heap_allocator_<char>());
        with_guarded_span_(3, payload_bytes, [&](sz_strings_span_t &borrowed) {
            sz_size_t reports[2];
            expect_equal(strings_outcome_(backend, verb, layouts.u32_tape(), nullptr, 3, borrowed, reports,
                                          scratch.data(), scratch.size()),
                         strings_outcome_t {sz_success_k, 0, expected, 0});
        });
    }
}

/** Unescapes an escape cut short at the end of its string, after a string that is not and before
 *  one that is empty or starts with the digits it lacks, naming it the first malformed. */
inline void check_strings_cut_short_escapes_(strings_backend_t const &backend) {
    struct truncated_escape_t {
        sz_escape_kind_t kind;
        char const *text;
    };
    truncated_escape_t const cut_short[] = {
        {sz_escape_json_k, R"(\)"},
        {sz_escape_json_k, R"(\u)"},
        {sz_escape_json_k, R"(\u00e)"},
        {sz_escape_json_k, R"(\ud83d)"},
        {sz_escape_json_k, R"(\ud83d\)"},
        {sz_escape_json_k, R"(\ud83d\ude0)"},
        {sz_escape_json_ascii_k, R"(\ud83d\u)"},
        {sz_escape_hex_k, "0"},
        {sz_escape_hex_k, "00f"},
        {sz_escape_url_k, "%"},
        {sz_escape_url_k, "%0"},
        {sz_escape_console_k, R"(\)"},
        {sz_escape_console_k, R"(\x)"},
        {sz_escape_console_k, R"(\x1)"},
        {sz_escape_console_k, R"(\u20)"},
        {sz_escape_csv_k, R"(")"},
        {sz_escape_csv_k, R"("open)"},
    };
    for (truncated_escape_t const &malformed : span_over(cut_short))
        for (char const *next : {"", "41"}) {
            strings_layouts_t const layouts({"", malformed.text, next});
            strings_outcome_t const outcome = strings_bounded_(backend, {sz_kernel_strings_unescape_k, malformed.kind},
                                                               layouts.u32_tape(), nullptr, 3);
            expect_true(outcome.status == sz_invalid_utf8_k && outcome.malformed_index == 1);
        }
}

/** Feeds one strings backend empty collections, exact tapes flanked by canaries at every input
 *  alignment, escapes cut short, and strings long enough to normalize through scratch, asserting
 *  it stays in bounds, refuses as stated, and names the first malformed string. */
inline void check_strings_safety_(strings_backend_t const &backend) {
    std::string const pattern = "e\xCC\x81\"<,%\\\x01\xff\xC3\xA9\xEF\xAC\x81";
    for (sz_size_t const length : span_over(backend_ladder_lengths_)) {
        std::string text;
        for (std::size_t index = 0; index != length; ++index) text.push_back(pattern[index % pattern.size()]);
        for (strings_verb_t const verb : strings_verbs_()) check_strings_borrowed_exactly_(backend, verb, text);
    }
    check_strings_empty_(backend);
    check_strings_lookup_in_place_(backend);
    check_strings_rows_gaps_(backend);
    check_strings_long_normalization_(backend);
    check_strings_cut_short_escapes_(backend);
    if (backend.split) check_strings_split_safety_(backend);
}

#pragma endregion Strings

#pragma region Find

/** The search kernels of one capability or of the dispatch points, null for a verb it lacks. */
struct find_backend_t {
    char const *name;
    sz_kernel_find_t find = nullptr;
    sz_kernel_find_t rfind = nullptr;
    sz_kernel_find_byte_t find_byte = nullptr;
    sz_kernel_find_byte_t rfind_byte = nullptr;
    sz_kernel_find_byteset_t find_byteset = nullptr;
    sz_kernel_find_byteset_t rfind_byteset = nullptr;
    sz_kernel_find_strings_t find_strings = nullptr;
};

/** Each first offset of @p needle in `strings[order[i]]`, or in every string without an order,
 *  found by @p find_strings over @p view into @p positions, one per string searched. */
inline void found_in_strings_(sz_kernel_find_strings_t find_strings, sz_strings_view_t const &view,
                              std::vector<sz_size_t> const *order, std::string_view needle,
                              std::span<sz_size_t> positions) {
    std::fill_n(positions.data(), positions.size(), (sz_size_t)42);
    expect_equal(find_strings(&view, order ? order->data() : nullptr, positions.size(), needle.data(), needle.size(),
                              positions.data(), nullptr),
                 sz_success_k);
}

/** The same offsets found one string at a time by @c std::string_view::find, the oracle. */
inline void found_alone_(std::vector<std::string> const &strings, std::vector<sz_size_t> const *order,
                         std::string_view needle, std::span<sz_size_t> positions) {
    for (std::size_t position = 0; position != positions.size(); ++position) {
        std::string_view const string = strings[order ? order->at(position) : position];
        std::size_t const match = string.find(needle);
        positions[position] = match != std::string_view::npos ? (sz_size_t)match : STRINGZILLA_SIZE_MAX;
    }
}

/** Holds a column search to known answers: matches crossing into the next string, empty strings and
 *  needles, and an order repeating strings. */
inline void check_find_strings_unit_(sz_kernel_find_strings_t find_strings) {
    sz_size_t const none = STRINGZILLA_SIZE_MAX;
    std::vector<sz_size_t> positions;
    auto const found = [&](std::vector<std::string> const &strings, std::string_view needle,
                           std::vector<sz_size_t> const *order = nullptr) -> std::vector<sz_size_t> const & {
        strings_layouts_t const layouts(strings);
        positions.resize(order ? order->size() : strings.size());
        found_in_strings_(find_strings, layouts.u32_tape(), order, needle, positions);
        return positions;
    };
    // A match crossing into the next string counts for neither, and an empty string holds none.
    expect_equal(found({"ab", "cd", "", "xabcd"}, "bc"), std::vector<sz_size_t>({none, none, none, 2}));
    expect_equal(found({"hello", "world", "ll"}, "ll"), std::vector<sz_size_t>({2, none, 0}));
    expect_equal(found({"a", "", "b"}, ""), std::vector<sz_size_t>({0, 0, 0}));
    std::vector<sz_size_t> const order {1, 1, 0};
    expect_equal(found({"x", "needle", "y"}, "needle", &order), std::vector<sz_size_t>({0, 0, none}));
}

/** Searches two strings whose payload ends where its allocation does, at every ladder length, for a
 *  needle filling the last bytes of the second, and for one a byte longer, running past its end. */
inline void check_find_strings_safety_(sz_kernel_find_strings_t find_strings) {
    for (sz_size_t const length : span_over(backend_ladder_lengths_))
        for (std::size_t const needle_length : {(std::size_t)1, (std::size_t)3, (std::size_t)16, (std::size_t)65}) {
            std::size_t const second_start = length / 2;
            if (needle_length > length - second_start) continue;
            std::vector<char> payload(length, 'a');
            std::memset(payload.data() + length - needle_length, 'z', needle_length);
            std::string const needle(needle_length + 1, 'z');
            sz_u32_t const offsets[3] = {0, static_cast<sz_u32_t>(second_start), static_cast<sz_u32_t>(length)};
            sz_strings_view_t const view = strings_tape_over_(payload.data(), offsets);
            sz_size_t positions[2] = {0, 0};
            expect_equal(find_strings(&view, nullptr, 2, needle.data(), needle_length, positions, nullptr),
                         sz_success_k);
            expect_true(positions[0] == STRINGZILLA_SIZE_MAX && positions[1] == length - needle_length - second_start);
            expect_equal(find_strings(&view, nullptr, 2, needle.data(), needle.size(), positions, nullptr),
                         sz_success_k);
            expect_true(positions[0] == STRINGZILLA_SIZE_MAX && positions[1] == STRINGZILLA_SIZE_MAX);
        }
}

/** Holds a column search to its strings searched one at a time, over every layout, in order and
 *  through repeating orders, with needles shorter and longer than a 64-byte block planted in no
 *  string, some, or every one, inside it, across its end, or in the last bytes of the payload. */
inline void check_find_strings_equivalence_(split_mix_generator_t &generator, char const *name,
                                            sz_kernel_find_strings_t find_strings) {
    std::vector<std::string> const characters = alphabet_characters("abc");
    static constexpr std::size_t needle_lengths[] = {0, 1, 2, 3, 4, 16, 63, 64, 65, 200};
    std::uniform_int_distribution<std::size_t> count_distribution(0, 150), empty_distribution(0, 7),
        needle_distribution(0, std::size(needle_lengths) - 1), density_distribution(0, 2);
    std::vector<sz_size_t> expected, found;
    for (std::size_t iteration = 0; iteration != scaled_iterations(60); ++iteration) {
        std::string const needle = random_string(generator, needle_lengths[needle_distribution(generator)], characters);
        std::uniform_int_distribution<std::size_t> length_distribution(0, 2 * needle.size() + 24);
        std::vector<std::size_t> starts {0};
        for (std::size_t count = count_distribution(generator); count; --count)
            starts.push_back(starts.back() + (empty_distribution(generator) ? length_distribution(generator) : 0));
        std::string payload = random_string(generator, starts.back(), characters);
        std::size_t const density = density_distribution(generator);
        std::bernoulli_distribution plant_distribution(density / 2.0);
        for (std::size_t index = 0; index + 1 < starts.size(); ++index) {
            if (starts[index] == starts[index + 1] || !plant_distribution(generator)) continue;
            std::size_t const at = std::uniform_int_distribution<std::size_t>(starts[index],
                                                                              starts[index + 1] - 1)(generator);
            std::size_t const planted = min_of(needle.size(), payload.size() - at);
            payload.replace(at, planted, needle, 0, planted);
        }
        if (density && payload.size() >= needle.size())
            payload.replace(payload.size() - needle.size(), needle.size(), needle);
        std::vector<std::string> strings;
        for (std::size_t index = 0; index + 1 < starts.size(); ++index)
            strings.push_back(payload.substr(starts[index], starts[index + 1] - starts[index]));
        std::vector<sz_size_t> order;
        if (!strings.empty()) {
            std::uniform_int_distribution<std::size_t> index_distribution(0, strings.size() - 1);
            order.resize(strings.size() + 3);
            for (sz_size_t &index : order) index = index_distribution(generator);
        }
        strings_layouts_t const layouts(strings);
        std::vector<sz_size_t> const *const selections[] = {nullptr, &order};
        for (std::vector<sz_size_t> const *selection : selections) {
            std::size_t const count = selection ? selection->size() : strings.size();
            expected.resize(count), found.resize(count);
            found_alone_(strings, selection, needle, expected);
            for (named_strings_t const &layout : layouts.all()) {
                found_in_strings_(find_strings, layout.view, selection, needle, found);
                if (found == expected) continue;
                fmt::println(stderr, "{}: find_strings of {:?} in {} {} differs from a search per string", name, needle,
                             layout.name, selection ? "reordered" : "in order");
                fail_backend_(name, "a column search disagreed with searching each string");
            }
        }
    }
}

/**
 *  @brief Drives one byte-scanner pair across the size ladder, with a match at either end or none.
 *
 *  The reverse scanners are the risky half: each backend reaches "last match" differently -
 *  predicate reversal, gather-reversal, or a leading-zero count with a hand-written offset
 *  correction - and all of it is index arithmetic that an eleven-byte literal never exercises.
 */
inline void check_find_byte_ladder_(find_backend_t const &backend) {
    std::string haystack;
    for (sz_size_t const length : span_over(backend_ladder_lengths_)) {
        haystack.assign((std::size_t)length, 'a');
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byte, haystack.data(), length, "z"), STRINGZILLA_NULL_CHAR,
                     "Forward byte scan must miss an absent byte");
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byte, haystack.data(), length, "z"), STRINGZILLA_NULL_CHAR,
                     "Reverse byte scan must miss an absent byte");

        sz_size_t const positions[] = {0, length / 2, length - 1};
        for (sz_size_t const position : span_over(positions)) {
            haystack.assign((std::size_t)length, 'a');
            haystack[(std::size_t)position] = 'z';
            sz_cptr_t const expected = haystack.data() + position;
            if (kernel_result<sz_cptr_t>(backend.find_byte, haystack.data(), length, "z") != expected) {
                fmt::println(stderr, "{}: find_byte missed the byte at {} of {}", backend.name, (std::size_t)position,
                             (std::size_t)length);
                expect_true(false, "Forward byte scan must find a lone match at every ladder length");
            }
            if (kernel_result<sz_cptr_t>(backend.rfind_byte, haystack.data(), length, "z") != expected) {
                fmt::println(stderr, "{}: rfind_byte missed the byte at {} of {}", backend.name, (std::size_t)position,
                             (std::size_t)length);
                expect_true(false, "Reverse byte scan must find a lone match at every ladder length");
            }
        }

        // Both ends occupied, so forward and reverse must disagree about which one they report.
        haystack.assign((std::size_t)length, 'a');
        haystack[0] = 'z', haystack[(std::size_t)length - 1] = 'z';
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byte, haystack.data(), length, "z"), haystack.data(),
                     "Forward byte scan must report the first of two matches");
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byte, haystack.data(), length, "z"),
                     haystack.data() + length - 1, "Reverse byte scan must report the last of two matches");
    }
}

/**
 *  @brief Holds one search backend to known answers in "hello world", then sweeps its byte scanners
 *      across the size ladder, since "hello world" only ever reaches a backend's scalar tail.
 *
 *  The substring "o" occurs at offsets 4 and 7, the needle "wor" at 6, and "xyz" nowhere; the
 *  byte 'l' at offsets 2, 3 and 9; the vowels first at 1 and last at 7, and no digit at all.
 */
inline void check_find_unit_(find_backend_t const &backend) {
    char const *hello = "hello world";
    sz_size_t const hello_length = (sz_size_t)std::strlen(hello); // 11 bytes

    if (backend.find) {
        expect_equal(kernel_result<sz_cptr_t>(backend.find, hello, hello_length, "o", 1), hello + 4);
        expect_equal(kernel_result<sz_cptr_t>(backend.find, hello, hello_length, "wor", 3), hello + 6);
        expect_equal(kernel_result<sz_cptr_t>(backend.find, hello, hello_length, "xyz", 3), STRINGZILLA_NULL_CHAR);
    }
    if (backend.rfind) {
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind, hello, hello_length, "o", 1), hello + 7);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind, hello, hello_length, "wor", 3), hello + 6);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind, hello, hello_length, "xyz", 3), STRINGZILLA_NULL_CHAR);

        // Needles over 256 bytes may be located by their last 256, whose occurrences overlap here:
        // the first one ends the haystack, and the only whole match starts one byte before it.
        std::string const long_needle = 'b' + std::string(299, 'a');
        std::string const long_haystack = long_needle + 'a';
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind, long_haystack.data(), long_haystack.size(),
                                              long_needle.data(), long_needle.size()),
                     long_haystack.data());
    }
    if (backend.find_strings) check_find_strings_unit_(backend.find_strings);
    if (backend.find_byte && backend.rfind_byte) {
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byte, hello, hello_length, "l"), hello + 2);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byte, hello, hello_length, "l"), hello + 9);
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byte, hello, hello_length, "z"), STRINGZILLA_NULL_CHAR);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byte, hello, hello_length, "z"), STRINGZILLA_NULL_CHAR);
        check_find_byte_ladder_(backend);
    }

    sz_byteset_t vowels, digits;
    sz_byteset_init(&vowels);
    for (char vowel : std::string_view("aeiou")) sz_byteset_add(&vowels, vowel);
    sz_byteset_init(&digits);
    sz_byteset_add(&digits, '0');
    sz_byteset_add(&digits, '9');
    if (backend.find_byteset) {
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byteset, hello, hello_length, &vowels), hello + 1);
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byteset, hello, hello_length, &digits),
                     STRINGZILLA_NULL_CHAR);
    }
    if (backend.rfind_byteset) {
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byteset, hello, hello_length, &vowels), hello + 7);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byteset, hello, hello_length, &digits),
                     STRINGZILLA_NULL_CHAR);
    }
}

/**
 *  @brief Cross-checks two substring-search kernels of the @b same operation, both forward or both
 *      backward, on random and hand-picked edge-case inputs.
 *
 *  The @p candidate must resolve every needle to the identical pointer the @p reference does, or
 *  both must return @c STRINGZILLA_NULL. Each haystack is replayed at every sub-cacheline alignment
 *  via @c for_each_cacheline_offset_, so a needle straddling a 64-byte boundary is exercised.
 */
inline void check_find_search_equivalence_(split_mix_generator_t &generator, char const *name,
                                           sz_kernel_find_t reference, sz_kernel_find_t candidate) {

    // Replays one haystack/needle pair at every intra-cacheline alignment and compares the kernels.
    auto compare_on = [&](std::string const &haystack_pattern, std::string const &needle) {
        for_each_cacheline_offset_(haystack_pattern.size(), [&](sz_ptr_t haystack,
                                                                [[maybe_unused]] std::size_t offset) {
            std::memcpy(haystack, haystack_pattern.data(), haystack_pattern.size());
            sz_size_t const haystack_length = (sz_size_t)haystack_pattern.size();
            sz_size_t const needle_length = (sz_size_t)needle.size();

            sz_cptr_t const result_reference = kernel_result<sz_cptr_t>(reference, haystack, haystack_length,
                                                                        needle.data(), needle_length);
            sz_cptr_t const result_candidate = kernel_result<sz_cptr_t>(candidate, haystack, haystack_length,
                                                                        needle.data(), needle_length);
            if (result_reference != result_candidate) {
                fmt::println(stderr,
                             "serial vs {}: substring search disagreed on a {}-byte needle in a {}-byte haystack", name,
                             (std::size_t)needle_length, (std::size_t)haystack_length);
                expect_true(false, "Candidate backend must resolve every needle to the same offset as the reference");
            }
        });
    };

    // Hand-picked edge cases: empty needle, not-found, needle at start, needle at end, needle equal
    // to the haystack, repeated occurrences, and an embedded NUL byte.
    compare_on("hello world", "");                                 // Empty needle
    compare_on("hello world", "xyz");                              // Not found
    compare_on("hello world", "hello");                            // Needle at the start
    compare_on("hello world", "world");                            // Needle at the end
    compare_on("hello world", "hello world");                      // Needle equals the haystack
    compare_on("abababab", "ab");                                  // Repeated occurrences
    compare_on(std::string("a\0bc\0a", 6), std::string("\0a", 2)); // Embedded NUL byte

    // Random haystacks and needles of assorted lengths.
    for (sz_size_t iteration = 0; iteration != scaled_iterations(200); ++iteration) {
        std::size_t const haystack_length = std::uniform_int_distribution<std::size_t>(0, 200)(generator);
        std::size_t const needle_length = std::uniform_int_distribution<std::size_t>(0, haystack_length + 4)(generator);
        // A small alphabet makes spurious and overlapping matches likely, stressing the kernels.
        std::string const haystack = random_string(generator, haystack_length, "abc");
        std::string const needle = random_string(generator, needle_length, "abc");
        compare_on(haystack, needle);
    }
}

/**
 *  @brief Cross-checks two byteset-search kernels of the @b same operation, both forward or both
 *      backward, on random and hand-picked edge-case inputs.
 *
 *  The @p candidate must resolve every byteset to the identical pointer the @p reference does, or
 *  both must return @c STRINGZILLA_NULL. Each haystack is replayed at every sub-cacheline alignment
 *  via @c for_each_cacheline_offset_, so a match straddling a 64-byte boundary is always exercised.
 */
inline void check_byteset_equivalence_(split_mix_generator_t &generator, char const *name,
                                       sz_kernel_find_byteset_t reference, sz_kernel_find_byteset_t candidate) {

    // The byteset of ASCII vowels, used for the hand-picked structured cases.
    sz_byteset_t vowels;
    sz_byteset_init(&vowels);
    for (char vowel : std::string_view("aeiou")) sz_byteset_add(&vowels, vowel);

    // Replays one haystack at every intra-cacheline alignment and compares the kernels.
    auto compare_on = [&](std::string const &haystack_pattern, sz_byteset_t const &byteset) {
        for_each_cacheline_offset_(haystack_pattern.size(), [&](sz_ptr_t haystack,
                                                                [[maybe_unused]] std::size_t offset) {
            std::memcpy(haystack, haystack_pattern.data(), haystack_pattern.size());
            sz_size_t const haystack_length = (sz_size_t)haystack_pattern.size();

            sz_cptr_t const result_reference = kernel_result<sz_cptr_t>(reference, haystack, haystack_length, &byteset);
            sz_cptr_t const result_candidate = kernel_result<sz_cptr_t>(candidate, haystack, haystack_length, &byteset);
            if (result_reference != result_candidate) {
                fmt::println(stderr, "serial vs {}: byteset search disagreed on a {}-byte haystack", name,
                             (std::size_t)haystack_length);
                expect_true(false, "Candidate backend must resolve every byteset to the same offset as the reference");
            }
        });
    };

    // Hand-picked edge cases: empty haystack, no member present, member at start, member at end,
    // all members, repeated members, and an embedded NUL byte.
    compare_on("", vowels);                         // Empty haystack
    compare_on("xyz wrld", vowels);                 // No member present
    compare_on("apple", vowels);                    // Member at the start
    compare_on("xyzo", vowels);                     // Member at the end
    compare_on("aeiou", vowels);                    // Every byte is a member
    compare_on("aaeeii", vowels);                   // Repeated members
    compare_on(std::string("x\0aey\0", 6), vowels); // Embedded NUL byte

    // Random haystacks of assorted lengths against a random byteset.
    for (sz_size_t iteration = 0; iteration != scaled_iterations(200); ++iteration) {
        sz_byteset_t random_byteset;
        sz_byteset_init(&random_byteset);
        std::size_t const members = std::uniform_int_distribution<std::size_t>(0, 16)(generator);
        for (std::size_t member = 0; member != members; ++member)
            sz_byteset_add(&random_byteset, (sz_u8_t)std::uniform_int_distribution<int>(0, 255)(generator));

        std::size_t const haystack_length = std::uniform_int_distribution<std::size_t>(0, 200)(generator);
        std::string haystack(haystack_length, '\0');
        randomize_string(generator, haystack);
        compare_on(haystack, random_byteset);
    }
}

/** Holds every search kernel of the @p candidate backend to the serial kernel of the same verb. */
inline void check_find_equivalence_(split_mix_generator_t &generator, find_backend_t const &candidate) {
    if (candidate.find) check_find_search_equivalence_(generator, candidate.name, sz_find_serial, candidate.find);
    if (candidate.rfind) check_find_search_equivalence_(generator, candidate.name, sz_rfind_serial, candidate.rfind);
    if (candidate.find_byteset)
        check_byteset_equivalence_(generator, candidate.name, sz_find_byteset_serial, candidate.find_byteset);
    if (candidate.rfind_byteset)
        check_byteset_equivalence_(generator, candidate.name, sz_rfind_byteset_serial, candidate.rfind_byteset);
    if (candidate.find_strings) check_find_strings_equivalence_(generator, candidate.name, candidate.find_strings);
}

/**
 *  @brief Degenerate and boundary shapes for one search backend, asserting survival and bounds.
 *
 *  Answers are not the subject here - a needle longer than its haystack, a zero length, or an empty
 *  byteset each has one defensible reply, and what matters is that the backend gives it without
 *  reading a byte it was not handed. The scanners run at every sub-cache-line alignment, since a
 *  misaligned tail is where an overlapping load reaches past the end.
 */
inline void check_find_safety_(find_backend_t const &backend) {
    char const *body = "the quick brown fox";
    sz_size_t const body_length = (sz_size_t)std::strlen(body);

    if (backend.find_byte && backend.rfind_byte) {
        if (kernel_result<sz_cptr_t>(backend.find_byte, body, 0, "a") != STRINGZILLA_NULL_CHAR) {
            fmt::println(stderr, "{}: find_byte reported a match in a zero-length haystack", backend.name);
            expect_true(false, "A zero-length haystack holds no byte to find");
        }
        if (kernel_result<sz_cptr_t>(backend.rfind_byte, body, 0, "a") != STRINGZILLA_NULL_CHAR) {
            fmt::println(stderr, "{}: rfind_byte reported a match in a zero-length haystack", backend.name);
            expect_true(false, "A zero-length haystack holds no byte to find");
        }
    }
    if (backend.find) {
        expect_equal(kernel_result<sz_cptr_t>(backend.find, body, 0, "a", 1), STRINGZILLA_NULL_CHAR);
        expect_equal(kernel_result<sz_cptr_t>(backend.find, body, 3, body, body_length), STRINGZILLA_NULL_CHAR);
    }
    if (backend.rfind) {
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind, body, 0, "a", 1), STRINGZILLA_NULL_CHAR);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind, body, 3, body, body_length), STRINGZILLA_NULL_CHAR);
    }
    if (backend.find_strings) check_find_strings_safety_(backend.find_strings);

    // An empty byteset matches nothing; a full one matches the first and last byte.
    sz_byteset_t empty_set, full_set;
    sz_byteset_init(&empty_set);
    sz_byteset_init(&full_set);
    for (int byte_value = 0; byte_value != 256; ++byte_value) sz_byteset_add_u8(&full_set, (sz_u8_t)byte_value);
    if (backend.find_byteset) {
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byteset, body, body_length, &empty_set),
                     STRINGZILLA_NULL_CHAR);
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byteset, body, body_length, &full_set), body);
        expect_equal(kernel_result<sz_cptr_t>(backend.find_byteset, body, 0, &full_set), STRINGZILLA_NULL_CHAR);
    }
    if (backend.rfind_byteset) {
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byteset, body, body_length, &empty_set),
                     STRINGZILLA_NULL_CHAR);
        expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byteset, body, body_length, &full_set),
                     body + body_length - 1);
    }

    // Every scanner at every sub-cache-line alignment, over a buffer without a match, then with one
    // at the end.
    for (sz_size_t length : span_over(backend_ladder_lengths_)) {
        for_each_cacheline_offset_((std::size_t)length, [&](sz_ptr_t buffer, std::size_t) {
            std::memset(buffer, 'a', (std::size_t)length);
            if (backend.find_byte)
                expect_equal(kernel_result<sz_cptr_t>(backend.find_byte, buffer, length, "z"), STRINGZILLA_NULL_CHAR);
            if (backend.rfind_byte)
                expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byte, buffer, length, "z"), STRINGZILLA_NULL_CHAR);
            if (backend.find)
                expect_equal(kernel_result<sz_cptr_t>(backend.find, buffer, length, "zz", 2), STRINGZILLA_NULL_CHAR);
            buffer[length - 1] = 'z';
            if (backend.find_byte)
                expect_equal(kernel_result<sz_cptr_t>(backend.find_byte, buffer, length, "z"), buffer + length - 1);
            if (backend.rfind_byte)
                expect_equal(kernel_result<sz_cptr_t>(backend.rfind_byte, buffer, length, "z"), buffer + length - 1);
        });
    }
}

#pragma endregion Find

#pragma region Hash

/** Parses a 64-character lowercase-hex SHA256 digest into 32 bytes. */
inline void sha256_digest_from_hex_(char const *hex, sz_u8_t (&digest)[STRINGZILLA_SHA256_DIGEST_LENGTH]) {
    auto nibble = [](char character) -> sz_u8_t {
        if (character >= '0' && character <= '9') return (sz_u8_t)(character - '0');
        return (sz_u8_t)(character - 'a' + 10);
    };
    for (std::size_t byte_index = 0; byte_index != STRINGZILLA_SHA256_DIGEST_LENGTH; ++byte_index)
        digest[byte_index] = (sz_u8_t)((nibble(hex[byte_index * 2]) << 4) | nibble(hex[byte_index * 2 + 1]));
}

/** A message paired with the digest it must produce, for known-answer testing. */
struct known_sha256_t {
    char const *message;
    char const *digest_hex;
};

/** Seven bytes whose fourth is NUL, which a kernel stopping at a terminator would cut to three. */
inline constexpr char interior_nul_[] = "abc\x00" // "\x00d" would be one escape
                                        "def";

/** The three canonical FIPS 180-4 vectors: empty, "abc", and the 56-byte two-block message. */
inline constexpr known_sha256_t known_sha256_vectors_[] = {
    {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},    //
    {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}, //
    {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",                 //
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
};

/** One hashing backend's one-shot and streaming kernels. */
struct hash_backend_t {
    sz_kernel_hash_t hash_kernel;
    sz_kernel_hash_state_init_t init_kernel;
    sz_kernel_hash_state_update_t update_kernel;
    sz_kernel_hash_state_digest_t digest_kernel;
    sz_kernel_hash_strings_t strings_kernel = nullptr;

    sz_u64_t operator()(sz_cptr_t text, sz_size_t length, sz_u64_t seed) const {
        return kernel_result<sz_u64_t>(hash_kernel, text, length, seed);
    }
    void init(sz_hash_state_t *state, sz_u64_t seed) const {
        expect_equal(init_kernel(state, seed, nullptr), sz_success_k);
    }
    void update(sz_hash_state_t *state, sz_cptr_t text, sz_size_t length) const {
        expect_equal(update_kernel(state, text, length, nullptr), sz_success_k);
    }
    sz_u64_t digest(sz_hash_state_t const *state) const { return kernel_result<sz_u64_t>(digest_kernel, state); }
};

/** One backend's batch multi-seed hash, beside the single-seed hash it must reduce to. */
struct hash_multiseed_backend_t {
    sz_kernel_hash_multiseed_t multiseed_kernel;
    sz_kernel_hash_t hash_kernel;

    void multiseed(sz_cptr_t text, sz_size_t length, sz_u64_t const *seeds, sz_size_t seed_count,
                   sz_u64_t *output) const {
        expect_equal(multiseed_kernel(text, length, seeds, seed_count, output, nullptr), sz_success_k);
    }
    sz_u64_t hash_one(sz_cptr_t text, sz_size_t length, sz_u64_t seed) const {
        return kernel_result<sz_u64_t>(hash_kernel, text, length, seed);
    }
};

/** One SHA256 backend's init, update and digest kernels. */
struct sha256_backend_t {
    sz_kernel_sha256_state_init_t init_kernel;
    sz_kernel_sha256_state_update_t update_kernel;
    sz_kernel_sha256_state_digest_t digest_kernel;

    void init(sz_sha256_state_t *state) const { expect_equal(init_kernel(state, nullptr), sz_success_k); }
    void update(sz_sha256_state_t *state, sz_cptr_t text, sz_size_t length) const {
        expect_equal(update_kernel(state, text, length, nullptr), sz_success_k);
    }
    void digest(sz_sha256_state_t *state, sz_u8_t *output) const {
        expect_equal(digest_kernel(state, output, nullptr), sz_success_k);
    }
};

/** One multi-state SHA256 backend's batch update and digest kernels. */
struct sha256_multistate_backend_t {
    sz_kernel_sha256_multistate_update_t update_kernel;
    sz_kernel_sha256_multistate_digest_t digest_kernel;

    void update(sz_sha256_state_t *states, sz_strings_view_t const *texts) const {
        expect_equal(update_kernel(states, texts, nullptr), sz_success_k);
    }
    void digest(sz_sha256_state_t const *states, sz_size_t states_count, sz_u8_t *digests) const {
        expect_equal(digest_kernel(states, states_count, digests, nullptr), sz_success_k);
    }
};

/** The serial hashing kernels, every other backend's reference. */
inline hash_backend_t hash_serial_backend_() noexcept {
    return {sz_hash_serial, sz_hash_state_init_serial, sz_hash_state_update_serial, sz_hash_state_digest_serial};
}

/** Runs one SHA256 backend over @p message and asserts the expected digest. */
inline void check_sha256_digest_(sha256_backend_t const &backend, std::string const &message,
                                 char const *expected_hex) {
    sz_sha256_state_t state;
    sz_u8_t produced[STRINGZILLA_SHA256_DIGEST_LENGTH], expected[STRINGZILLA_SHA256_DIGEST_LENGTH];
    sha256_digest_from_hex_(expected_hex, expected);
    backend.init(&state);
    backend.update(&state, message.data(), (sz_size_t)message.size());
    backend.digest(&state, produced);
    expect_equal(std::memcmp(produced, expected, STRINGZILLA_SHA256_DIGEST_LENGTH), 0);
}

/** Holds one SHA256 backend to the FIPS 180-4 vectors and to every byte of @c interior_nul_. */
inline void check_sha256_unit_(sha256_backend_t const &backend) {
    for (known_sha256_t const &vector : span_over(known_sha256_vectors_))
        check_sha256_digest_(backend, vector.message, vector.digest_hex);
    check_sha256_digest_(backend, std::string(interior_nul_, 7),
                         "516a5e926ce20c5f4d80f00e1a01abdf14986def6588d6abeed9fce090bc660c");
}

/** Holds one multi-state SHA256 backend to the FIPS 180-4 vectors hashed as one batch, so it is
 *  pinned to known digests rather than only to another implementation of itself. */
inline void check_sha256_multistate_unit_(sha256_multistate_backend_t const &backend) {
    std::size_t const vectors_count = span_over(known_sha256_vectors_).size();
    std::vector<sz_sha256_state_t> states(vectors_count);
    std::vector<sz_u8_t> produced(vectors_count * STRINGZILLA_SHA256_DIGEST_LENGTH);
    std::vector<sz_string_view_t> messages(vectors_count);
    sz_u8_t expected[STRINGZILLA_SHA256_DIGEST_LENGTH];
    for (std::size_t lane_index = 0; lane_index != vectors_count; ++lane_index) {
        expect_equal(sz_sha256_state_init_serial(&states[lane_index], nullptr), sz_success_k);
        messages[lane_index].start = known_sha256_vectors_[lane_index].message;
        messages[lane_index].length = (sz_size_t)std::strlen(known_sha256_vectors_[lane_index].message);
    }
    sz_strings_view_t texts;
    sz_strings_from_string_views(messages.data(), vectors_count, &texts);
    backend.update(states.data(), &texts);
    backend.digest(states.data(), (sz_size_t)vectors_count, produced.data());
    for (std::size_t lane_index = 0; lane_index != vectors_count; ++lane_index) {
        sha256_digest_from_hex_(known_sha256_vectors_[lane_index].digest_hex, expected);
        expect_equal(std::memcmp(&produced[lane_index * STRINGZILLA_SHA256_DIGEST_LENGTH], expected,
                                 STRINGZILLA_SHA256_DIGEST_LENGTH),
                     0, "Multi-state digest disagreed with the known-answer digest for this lane");
    }
}

/** Holds one byte sum to known totals: "abc" sums to 0x126, an interior NUL is read past, and the
 *  empty input sums to zero. */
inline void check_bytesum_unit_(sz_kernel_bytesum_t bytesum) {
    expect_equal(kernel_result<sz_u64_t>(bytesum, "abc", 3), 0x126u);
    expect_equal(kernel_result<sz_u64_t>(bytesum, interior_nul_, 7), 0x255u);
    expect_equal(kernel_result<sz_u64_t>(bytesum, "", 0), 0);
}

/** Holds one hash to what a dropped seed or a short read would break: the seed reaches it at a
 *  short and a multi-word length, it reads past an interior NUL, and empty input hashes stably. */
inline void check_hash_unit_(sz_kernel_hash_t hash) {
    expect_true(kernel_result<sz_u64_t>(hash, "abc", 3, 100) != kernel_result<sz_u64_t>(hash, "abc", 3, 200));
    expect_true(kernel_result<sz_u64_t>(hash, "abcdefgh", 8, 0) != kernel_result<sz_u64_t>(hash, "abcdefgh", 8, 7));
    expect_true(kernel_result<sz_u64_t>(hash, interior_nul_, 7, 0) !=
                kernel_result<sz_u64_t>(hash, interior_nul_, 3, 0));
    expect_equal(kernel_result<sz_u64_t>(hash, "", 0, 0), kernel_result<sz_u64_t>(hash, "", 0, 0));
}

/**
 *  @brief Cross-checks a byte-summing backend against serial across lengths and alignments.
 *
 *  The wide kernels split a buffer into an unaligned head, an aligned body, and a tail, so sweeping
 *  cache-line offsets is what reaches the head and tail paths at all. The AVX-512 tiers
 *  additionally switch to non-temporal loads and bidirectional traversal past a megabyte, which
 *  only one oversized input reaches.
 */
inline void check_bytesum_equivalence_(split_mix_generator_t &generator, sz_kernel_bytesum_t candidate) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(200);
    auto reference_sum = [](sz_cptr_t text, sz_size_t length) {
        return kernel_result<sz_u64_t>(sz_bytesum_serial, text, length);
    };
    auto candidate_sum = [&](sz_cptr_t text, sz_size_t length) {
        return kernel_result<sz_u64_t>(candidate, text, length);
    };

    // A sum of bytes is order-independent, so a run of one repeated byte must total `length * byte`
    // on any backend. This invariant holds without consulting the reference at all.
    std::vector<std::size_t> const uniform_lengths = {0, 1, 63, 64, 65, 4096};
    for (auto length : uniform_lengths) {
        std::string const uniform(length, static_cast<char>(0xA5));
        expect_equal(candidate_sum(uniform.data(), static_cast<sz_size_t>(length)),
                     static_cast<sz_u64_t>(length) * 0xA5ull,
                     "Byte sum of a uniform buffer must equal length times the repeated byte");
    }

    // The fixed ladder covers the sub-register, register, cache-line, and multi-block tiers; each
    // length is walked across cache-line offsets so the head and tail paths see every misalignment.
    std::vector<std::size_t> const lengths = {1, 11, 23, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000};
    for (auto length : lengths)
        for_each_cacheline_offset_(length, [&](sz_ptr_t pointer, [[maybe_unused]] std::size_t offset) {
            randomize_string(generator, {pointer, length});
            expect_equal(reference_sum(pointer, static_cast<sz_size_t>(length)),
                         candidate_sum(pointer, static_cast<sz_size_t>(length)),
                         "Byte sum backend disagreed with the reference at this length and cache-line offset");
        });

    // Beyond the ladder, fuzz a contiguous run of random lengths at a single alignment.
    std::string text;
    for (sz_size_t length = 0; length != inputs; ++length) {
        text.resize(length);
        randomize_string(generator, text);
        expect_equal(reference_sum(text.data(), length), candidate_sum(text.data(), length),
                     "Byte sum backend disagreed with the reference at this fuzzed length");
    }

    // One oversized input, since the Skylake and Ice Lake kernels take a different branch past a
    // megabyte. The trailing bytes keep the buffer off a page boundary so the head and tail still
    // have work to do.
    std::string huge(1024ull * 1024ull + 129ull, '\0');
    randomize_string(generator, huge);
    expect_equal(reference_sum(huge.data(), (sz_size_t)huge.size()), candidate_sum(huge.data(), (sz_size_t)huge.size()),
                 "Byte sum backend disagreed with the reference on the oversized, past-a-megabyte input");
}

/** Each hash of `strings[order[i]]`, or of every string without an order, as @p hash_strings
 *  computes it over @p view under @p seed, into @p hashes, one per string hashed. */
inline void hashed_in_strings_(sz_kernel_hash_strings_t hash_strings, sz_strings_view_t const &view,
                               std::vector<sz_size_t> const *order, sz_u64_t seed, std::span<sz_u64_t> hashes) {
    std::fill_n(hashes.data(), hashes.size(), (sz_u64_t)0); // an empty span may be null, which `memset` rejects
    expect_equal(hash_strings(&view, order ? order->data() : nullptr, hashes.size(), seed, hashes.data(), nullptr),
                 sz_success_k);
}

/** Each hash of the same strings as @c sz_hash_serial computes it for one string alone. */
inline void hashed_alone_(std::vector<std::string> const &strings, std::vector<sz_size_t> const *order, sz_u64_t seed,
                          std::span<sz_u64_t> hashes) {
    for (std::size_t position = 0; position != hashes.size(); ++position) {
        std::string const &string = strings[order ? order->at(position) : position];
        hashes[position] = kernel_result<sz_u64_t>(sz_hash_serial, string.data(), string.size(), seed);
    }
}

/** The key lengths a column hash is held to: empty, around every 16-byte block, and past the 64
 *  bytes a window of keys reads. */
inline constexpr std::size_t hash_strings_key_lengths_[] = {0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 200};

/** Holds a column hash to @c sz_hash_serial key by key: over every layout, in order and through a
 *  repeating order, at every count past the widest window a backend hashes at once, with keys
 *  around every 16-byte block and past the 64 bytes a window reads. */
inline void check_hash_strings_equivalence_(split_mix_generator_t &generator, char const *name,
                                            sz_kernel_hash_strings_t hash_strings) {
    std::vector<sz_u64_t> hashed, expected;
    for (std::size_t iteration = 0; iteration != scaled_iterations(40); ++iteration) {
        // Odd iterations keep every key within 64 bytes, so whole columns hash in windows.
        std::uniform_int_distribution<std::size_t> length_index_distribution(0, iteration % 2 ? 12 : 14);
        std::vector<std::string> strings(iteration);
        for (std::string &string : strings) {
            string.resize(hash_strings_key_lengths_[length_index_distribution(generator)]);
            randomize_string(generator, string);
        }
        std::vector<sz_size_t> order;
        if (!strings.empty()) {
            std::uniform_int_distribution<std::size_t> index_distribution(0, strings.size() - 1);
            order.resize(strings.size() + 3);
            for (sz_size_t &index : order) index = index_distribution(generator);
        }
        sz_u64_t const seed = generator();
        strings_layouts_t const layouts(strings);
        std::vector<sz_size_t> const *const selections[] = {nullptr, &order};
        for (std::vector<sz_size_t> const *selection : selections) {
            std::size_t const count = selection ? selection->size() : strings.size();
            hashed.resize(count), expected.resize(count);
            hashed_alone_(strings, selection, seed, expected);
            for (named_strings_t const &layout : layouts.all()) {
                hashed_in_strings_(hash_strings, layout.view, selection, seed, hashed);
                if (hashed == expected) continue;
                fmt::println(stderr, "{}: hash_strings over {} {} differs from hashing each string", name, layout.name,
                             selection ? "reordered" : "in order");
                fail_backend_(name, "a column hash disagreed with hashing each string");
            }
        }
    }
}

/** Hashes keys of every boundary length filling payloads of every ladder length, each allocated to
 *  its exact size, so a load past its end trips the address sanitizer, read in order and through an
 *  order revisiting them. */
inline void check_hash_strings_safety_(sz_kernel_hash_strings_t hash_strings) {
    std::vector<sz_u64_t> hashed, expected;
    for (sz_size_t const length : span_over(backend_ladder_lengths_)) {
        std::vector<std::string> keys;
        std::vector<sz_u32_t> u32_offsets {0};
        std::vector<sz_u64_t> u64_offsets {0};
        std::string joined;
        for (std::size_t row = 0; joined.size() != length; ++row) {
            std::size_t const key_length = min_of(hash_strings_key_lengths_[row % 13], length - joined.size());
            keys.emplace_back(key_length, static_cast<char>('a' + row % 26));
            joined += keys.back();
            u32_offsets.push_back(static_cast<sz_u32_t>(joined.size())), u64_offsets.push_back(joined.size());
        }
        std::vector<char> const payload(joined.begin(), joined.end());
        std::vector<sz_size_t> order(keys.size() * 2);
        for (std::size_t position = 0; position != order.size(); ++position)
            order[position] = keys.size() - 1 - position % keys.size();
        std::vector<sz_size_t> const *const selections[] = {nullptr, &order};
        for (sz_strings_view_t const &view :
             {strings_tape_over_(payload.data(), u32_offsets), strings_tape_over_(payload.data(), u64_offsets)})
            for (std::vector<sz_size_t> const *selection : selections) {
                std::size_t const count = selection ? selection->size() : keys.size();
                hashed.resize(count), expected.resize(count);
                hashed_in_strings_(hash_strings, view, selection, 42, hashed);
                hashed_alone_(keys, selection, 42, expected);
                expect_equal(hashed, expected,
                             "A column hash disagreed with hashing each string at the end of its payload");
            }
    }
}

/**
 *  @brief Hashes strings through a candidate backend and serial, one-shot and streamed, expecting
 *      identical digests and identical states.
 *
 *  The test covers increasingly long and complex strings, starting with "abcabc..." repetitions and
 *  progressing towards corner cases like empty strings, all-zero inputs, zero seeds, and so on.
 */
inline void check_hash_equivalence_(split_mix_generator_t &generator, hash_backend_t const &candidate) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(200);
    hash_backend_t const reference = hash_serial_backend_();

    auto test_on_seed = [&](std::string const &text, sz_u64_t seed) {
        // Compute the entire hash at once, expecting the same output
        sz_u64_t result_base = reference(text.data(), text.size(), seed);
        sz_u64_t result_simd = candidate(text.data(), text.size(), seed);
        expect_equal(result_base, result_simd, "Hash backend disagreed with the reference on the one-shot digest");

        // Compare incremental hashing across platforms
        sz_hash_state_t state_base, state_simd;
        reference.init(&state_base, seed);
        candidate.init(&state_simd, seed);
        expect_equal(sz_hash_state_equal(&state_base, &state_base), sz_true_k); // Self-equality
        expect_equal(sz_hash_state_equal(&state_simd, &state_simd), sz_true_k); // Self-equality
        expect_equal(sz_hash_state_equal(&state_base, &state_simd), sz_true_k); // Same across platforms

        // Let's also create an intentionally misaligned version of the state,
        // assuming some of the SIMD instructions may require alignment.
        sz_align_(64) char state_misaligned_buffer[sizeof(sz_hash_state_t) + 1];
        sz_hash_state_t &state_misaligned = *reinterpret_cast<sz_hash_state_t *>(state_misaligned_buffer + 1);
        candidate.init(&state_misaligned, seed);
        expect_equal(sz_hash_state_equal(&state_base, &state_misaligned), sz_true_k);

        // Try breaking those strings into arbitrary chunks, expecting the same output in the
        // streaming mode. The length of each chunk and the number of chunks will be determined with
        // a coin toss.
        iterate_in_random_slices(generator, text, [&](std::string slice) {
            reference.update(&state_base, slice.data(), slice.size());
            candidate.update(&state_simd, slice.data(), slice.size());
            expect_equal(sz_hash_state_equal(&state_base, &state_simd), sz_true_k);

            candidate.update(&state_misaligned, slice.data(), slice.size());
            expect_equal(sz_hash_state_equal(&state_base, &state_misaligned), sz_true_k);

            result_base = reference.digest(&state_base);
            result_simd = candidate.digest(&state_simd);
            expect_equal(result_base, result_simd, "Hash backend disagreed with the reference after a streamed slice");
            sz_u64_t result_misaligned = candidate.digest(&state_misaligned);
            expect_equal(result_base, result_misaligned, "Misaligned hash state disagreed with the aligned digest");
        });
    };

    // Let's try different-length strings repeating a "abc" pattern:
    std::vector<sz_u64_t> seeds = {
        0u,
        42u,                                    //
        (std::numeric_limits<sz_u32_t>::max)(), //
        (std::numeric_limits<sz_u64_t>::max)(), //
    };
    // A fixed repeat ladder: `inputs` already carries the multiplier, so scaling both compounds.
    for (auto seed : seeds)
        for (std::size_t copies = 1; copies != 100; ++copies) //
            test_on_seed(repeat("abc", copies), seed);

    // Let's try truly random inputs of different lengths, placing each input at every
    // sub-cache-line offset so serial-vs-ISA agreement is checked across all alignments the SIMD
    // kernels may hit.
    for (sz_size_t length = 0; length != inputs; ++length) {
        for_each_cacheline_offset_(length, [&](sz_ptr_t pointer, [[maybe_unused]] std::size_t offset) {
            randomize_string(generator, {pointer, length});
            std::string text(pointer, length);
            for (auto seed : seeds) test_on_seed(text, seed);
        });
    }
    if (!candidate.strings_kernel) return;
    check_hash_strings_equivalence_(generator, "hash_strings", candidate.strings_kernel);
    check_hash_strings_safety_(candidate.strings_kernel);
}

/**
 *  @brief Verifies a backend's batch multi-seed output equals a loop of its own single-seed hashes,
 *      across many lengths and seed counts, covering the 4-lane tail handling.
 *
 *  This is a single-backend self-consistency check: the candidate's @c multiseed must agree with
 *  its own @c hash_one for every seed, so a wrong shared constant in both is still caught against
 *  the per-seed reduction rather than a sibling backend. Every length is hashed by every seeded
 *  kernel, so the length count is the whole budget.
 */
inline void check_hash_multiseed_equivalence_(split_mix_generator_t &generator,
                                              hash_multiseed_backend_t const &candidate) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(512);

    // Enough seeds to exercise full 4-wide groups plus every 1..3-seed tail remainder.
    std::vector<sz_u64_t> seeds = {0u,
                                   1u,
                                   42u,
                                   314159u,
                                   (std::numeric_limits<sz_u32_t>::max)(),
                                   (std::numeric_limits<sz_u64_t>::max)(),
                                   7u,
                                   8u,
                                   9u,
                                   10u,
                                   11u,
                                   12u,
                                   13u,
                                   14u,
                                   15u,
                                   16u,
                                   17u};

    auto check = [&](std::string const &text) {
        for (std::size_t seed_count = 0; seed_count <= seeds.size(); ++seed_count) {
            // One guard slot past the end catches any write beyond `seed_count`.
            std::vector<sz_u64_t> output(seed_count + 1, 0xDEADBEEFDEADBEEFull);
            candidate.multiseed(text.data(), text.size(), seeds.data(), seed_count, output.data());
            for (std::size_t index = 0; index < seed_count; ++index)
                expect_equal(output[index], candidate.hash_one(text.data(), text.size(), seeds[index]),
                             "Multi-seed output disagreed with the single-seed hash at this seed index");
            expect_equal(output[seed_count], 0xDEADBEEFDEADBEEFull); // No overwrite past `seed_count`
        }
    };

    // Cover the minimal (<= 64 byte) ladder boundaries and the wide path, well past the 64-byte
    // tier and into a few kilobytes so the shared-input load over multiple blocks is exercised too.
    for (std::size_t length = 0; length != inputs; ++length) {
        std::string text(length, '\0');
        randomize_string(generator, text);
        check(text);
    }
}

/** Tests a Pseudo-Random Number Generator (PRNG), ensuring that the same nonce produces exactly the
 *  same output from the candidate as from serial. */
inline void check_fill_random_equivalence_(sz_kernel_fill_random_t candidate) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(200);

    auto test_on_nonce = [&](std::size_t length, sz_u64_t nonce) {
        std::string text_base(length, '\0');
        std::string text_simd(length, '\0');
        expect_equal(sz_fill_random_serial(&text_base[0], static_cast<sz_size_t>(length), nonce, nullptr),
                     sz_success_k);
        expect_equal(candidate(&text_simd[0], static_cast<sz_size_t>(length), nonce, nullptr), sz_success_k);
        expect_equal(text_base, text_simd, "PRNG backend disagreed with the reference for this nonce and length");
    };

    // Boundary nonces are always exercised, including the 0 and max extremes:
    std::vector<sz_u64_t> nonces = {
        0u,
        42u,                                    //
        (std::numeric_limits<sz_u32_t>::max)(), //
        (std::numeric_limits<sz_u64_t>::max)(), //
    };

    // The fixed structured lengths cover the sub-cache-line, cache-line, and multi-block tiers;
    // every nonce is checked against all of them at multiplier 1.0.
    std::vector<std::size_t> lengths = {1, 11, 23, 37, 40, 51, 64, 128, 1000};
    for (auto nonce : nonces)
        for (auto length : lengths) //
            test_on_nonce(length, nonce);

    // Beyond the structured ladder, fuzz a contiguous run of random lengths.
    for (sz_size_t length = 0; length != inputs; ++length)
        for (auto nonce : nonces) //
            test_on_nonce(length, nonce);
}

/** Cross-checks a SHA256 backend against serial on random inputs, one-shot and incremental. The
 *  known-answer FIPS 180-4 vectors live in @c check_sha256_unit_. */
inline void check_sha256_equivalence_(split_mix_generator_t &generator, sha256_backend_t const &candidate) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(256);
    sha256_backend_t const reference {sz_sha256_state_init_serial, sz_sha256_state_update_serial,
                                      sz_sha256_state_digest_serial};

    // Test random inputs of various lengths
    for (sz_size_t length = 0; length <= inputs; ++length) {
        std::string random_text(length, '\0');
        randomize_string(generator, random_text);

        sz_sha256_state_t state_base, state_simd;
        sz_u8_t digest_base_result[STRINGZILLA_SHA256_DIGEST_LENGTH],
            digest_simd_result[STRINGZILLA_SHA256_DIGEST_LENGTH];

        // One-shot hashing
        reference.init(&state_base);
        candidate.init(&state_simd);
        reference.update(&state_base, random_text.data(), length);
        candidate.update(&state_simd, random_text.data(), length);
        reference.digest(&state_base, digest_base_result);
        candidate.digest(&state_simd, digest_simd_result);
        expect_equal(std::memcmp(digest_base_result, digest_simd_result, STRINGZILLA_SHA256_DIGEST_LENGTH), 0,
                     "SHA256 backend disagreed with the reference on the one-shot digest at this length");

        // Incremental hashing with random chunks
        reference.init(&state_base);
        candidate.init(&state_simd);
        iterate_in_random_slices(generator, random_text, [&](std::string slice) {
            reference.update(&state_base, slice.data(), slice.size());
            candidate.update(&state_simd, slice.data(), slice.size());
        });
        reference.digest(&state_base, digest_base_result);
        candidate.digest(&state_simd, digest_simd_result);
        expect_equal(std::memcmp(digest_base_result, digest_simd_result, STRINGZILLA_SHA256_DIGEST_LENGTH), 0,
                     "SHA256 backend disagreed with the reference on the incrementally streamed digest");
    }
}

/**
 *  @brief Compares a multi-state SHA256 backend with serial over batches of random-shaped messages.
 *
 *  Sweeps every lane count up to the bound, so batches that fall one lane short of a vector width
 *  take a different path through the kernel than batches that fill it. Each batch is fed twice:
 *  once in a single call, then again split into random per-lane slices, which is what carries a
 *  partial block across calls. Both digest buffers keep a guard lane past the end, since a batched
 *  kernel that miscounts lanes would otherwise corrupt the caller's memory silently.
 *
 *  Messages reach several blocks rather than the one a 64-byte bound would give, because lanes
 *  retire from the wide loop independently: a batch where every lane owns the same number of blocks
 *  never exercises the retirement order, the countdown, or the rule that parks a finished lane's
 *  cursor on its last full block. Each batch carries one message per lane, so the work is quadratic
 *  in the bound.
 */
inline void check_sha256_multistate_equivalence_(split_mix_generator_t &generator,
                                                 sha256_multistate_backend_t const &candidate) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(64);
    sha256_multistate_backend_t const reference {sz_sha256_multistate_update_serial,
                                                 sz_sha256_multistate_digest_serial};

    for (sz_size_t lanes_count = 0; lanes_count <= inputs; ++lanes_count) {
        std::vector<std::string> messages;
        fuzzy_config_t config;
        config.batch_size = (std::size_t)lanes_count;
        config.min_string_length = 0;
        config.max_string_length = (std::size_t)inputs * STRINGZILLA_SHA256_BLOCK_LENGTH / 8;
        randomize_strings(generator, config, messages);

        std::vector<sz_sha256_state_t> reference_states(lanes_count ? lanes_count : 1);
        std::vector<sz_sha256_state_t> candidate_states(lanes_count ? lanes_count : 1);
        std::vector<sz_u8_t> reference_digests((lanes_count + 1) * STRINGZILLA_SHA256_DIGEST_LENGTH, 0xA5);
        std::vector<sz_u8_t> candidate_digests((lanes_count + 1) * STRINGZILLA_SHA256_DIGEST_LENGTH, 0xA5);
        auto init_lanes = [&] {
            for (std::size_t lane_index = 0; lane_index != messages.size(); ++lane_index) {
                expect_equal(sz_sha256_state_init_serial(&reference_states[lane_index], nullptr), sz_success_k);
                expect_equal(sz_sha256_state_init_serial(&candidate_states[lane_index], nullptr), sz_success_k);
            }
        };
        init_lanes();

        // One-shot: every lane consumes its whole message in a single call
        sz_strings_view_t const texts = strings_from_(messages);
        reference.update(reference_states.data(), &texts);
        candidate.update(candidate_states.data(), &texts);
        reference.digest(reference_states.data(), lanes_count, reference_digests.data());
        candidate.digest(candidate_states.data(), lanes_count, candidate_digests.data());
        expect_equal(std::memcmp(reference_digests.data(), candidate_digests.data(),
                                 lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH),
                     0, "Multi-state backend disagreed with the reference on the one-shot batch digest");

        // Incremental: the same messages, cut into random per-lane slices across several calls
        init_lanes();
        // The slices are windows into the messages the caller already holds, not copies, so the
        // kernels see a cursor advancing through one stable buffer, as a real caller streams.
        std::vector<std::size_t> offsets(messages.size(), 0);
        std::vector<sz_string_view_t> slices(messages.size());
        std::size_t remaining_lanes = messages.size();
        while (remaining_lanes != 0) {
            remaining_lanes = 0;
            for (std::size_t lane_index = 0; lane_index != messages.size(); ++lane_index) {
                std::size_t const left = messages[lane_index].size() - offsets[lane_index];
                std::uniform_int_distribution<std::size_t> slice_length_distribution(0, left);
                std::size_t const take = slice_length_distribution(generator);
                slices[lane_index].start = messages[lane_index].data() + offsets[lane_index];
                slices[lane_index].length = (sz_size_t)take;
                offsets[lane_index] += take;
                if (offsets[lane_index] != messages[lane_index].size()) ++remaining_lanes;
            }
            sz_strings_view_t slice_texts;
            sz_strings_from_string_views(slices.data(), slices.size(), &slice_texts);
            reference.update(reference_states.data(), &slice_texts);
            candidate.update(candidate_states.data(), &slice_texts);
        }
        reference.digest(reference_states.data(), lanes_count, reference_digests.data());
        candidate.digest(candidate_states.data(), lanes_count, candidate_digests.data());
        expect_equal(std::memcmp(reference_digests.data(), candidate_digests.data(),
                                 lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH),
                     0, "Multi-state backend disagreed with the reference on the incrementally sliced batch digest");

        for (std::size_t guard_index = 0; guard_index != STRINGZILLA_SHA256_DIGEST_LENGTH;
             ++guard_index) // No overwrite past the last lane
            expect_equal(candidate_digests[lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH + guard_index], 0xA5);

        // Buffered head: each lane parks a different partial block, then the next call completes
        // some of them and not others. Random slicing reaches this only by luck, but it is the one
        // path where lanes compress out of a buffer rather than out of the caller's bytes, under a
        // mask of its own.
        init_lanes();
        for (std::size_t pass_index = 0; pass_index != 2; ++pass_index) {
            for (std::size_t lane_index = 0; lane_index != messages.size(); ++lane_index) {
                std::size_t const parked = 1 + lane_index % (STRINGZILLA_SHA256_BLOCK_LENGTH - 1);
                std::size_t const first = parked < messages[lane_index].size() ? parked : messages[lane_index].size();
                std::size_t const offset = pass_index == 0 ? 0 : first;
                std::size_t const length = pass_index == 0 ? first : messages[lane_index].size() - first;
                slices[lane_index].start = messages[lane_index].data() + offset;
                slices[lane_index].length = (sz_size_t)length;
            }
            sz_strings_view_t parked_texts;
            sz_strings_from_string_views(slices.data(), slices.size(), &parked_texts);
            reference.update(reference_states.data(), &parked_texts);
            candidate.update(candidate_states.data(), &parked_texts);
        }
        reference.digest(reference_states.data(), lanes_count, reference_digests.data());
        candidate.digest(candidate_states.data(), lanes_count, candidate_digests.data());
        expect_equal(std::memcmp(reference_digests.data(), candidate_digests.data(),
                                 lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH),
                     0, "Multi-state backend disagreed with the reference on the buffered-head batch digest");
    }
}

#pragma endregion Hash

#pragma region Cipher

/** Decodes a hexadecimal literal into bytes, returning how many were written. */
inline std::size_t bytes_from_hex_(char const *hex, sz_u8_t *output) noexcept {
    auto nibble = [](char character) -> sz_u8_t {
        return (sz_u8_t)(character <= '9' ? character - '0' : (character | 32) - 'a' + 10);
    };
    std::size_t written = 0;
    for (; hex[written * 2] != '\0' && hex[written * 2 + 1] != '\0'; ++written)
        output[written] = (sz_u8_t)((nibble(hex[written * 2]) << 4) | nibble(hex[written * 2 + 1]));
    return written;
}

/** One published Galois/counter mode vector, spelled out rather than derived from any backend. */
struct known_gcm_t {
    char const *key_hex;
    char const *nonce_hex;
    char const *associated_hex;
    char const *plaintext_hex;
    char const *ciphertext_hex;
    char const *tag_hex;
};

/**
 *  @brief Cases 13 through 16 of McGrew and Viega's Galois/counter mode note, the ones NIST's own
 *      validation suite is built from.
 *
 *  Values longer than a line are split into adjacent literals at 32-byte boundaries, so the
 *  formatter has no reason to re-break them somewhere less readable.
 */
inline constexpr known_gcm_t known_gcm_vectors_[] = {
    // Empty message, empty associated data.
    {"0000000000000000000000000000000000000000000000000000000000000000", //
     "000000000000000000000000",                                         //
     "",                                                                 //
     "",                                                                 //
     "",                                                                 //
     "530f8afbc74536b9a963b4f1c4cb738b"},
    // One zero block, empty associated data.
    {"0000000000000000000000000000000000000000000000000000000000000000", //
     "000000000000000000000000",                                         //
     "",                                                                 //
     "00000000000000000000000000000000",                                 //
     "cea7403d4d606b6e074ec5d3baf39d18",                                 //
     "d0d1c8a799996bf0265b98b5d48ab919"},
    // Four whole blocks, empty associated data.
    {"feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", //
     "cafebabefacedbaddecaf888",                                         //
     "",                                                                 //
     "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"  //
     "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255", //
     "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"  //
     "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad", //
     "b094dac5d93471bdec1a502270e3cc6c"},
    // A partial trailing block plus associated data, which exercises both zero pads.
    {"feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", //
     "cafebabefacedbaddecaf888",                                         //
     "feedfacedeadbeeffeedfacedeadbeefabaddad2",                         //
     "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"  //
     "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",         //
     "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"  //
     "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",         //
     "76fc6ece0f4e1768cddf8853bb2d551b"},
};

/**
 *  @brief NIST SP 800-38A F.5.5, the AES-256 counter mode encryption vector.
 *
 *  That vector names a full 128-bit initial counter block incremented across its whole width, while
 *  @c sz_aes256_ctr_xor_best builds its counter from a twelve-byte nonce and a 32-bit block index
 *  starting at zero. The two coincide exactly when the stream is entered at the block index the
 *  published counter spells out, which is what the byte offset reaches, and the low 32 bits carry
 *  nowhere across four blocks.
 */
struct known_ctr_t {
    char const *key_hex;
    char const *nonce_hex;
    sz_u64_t byte_offset;
    char const *plaintext_hex;
    char const *ciphertext_hex;
};

inline constexpr known_ctr_t known_ctr_vectors_[] = {
    {"603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4", //
     "f0f1f2f3f4f5f6f7f8f9fafb",                                         //
     (sz_u64_t)0xFCFDFEFFull * STRINGZILLA_AES_BLOCK_LENGTH,             //
     "6bc1bee22e409f96e93d7e117393172a"                                  //
     "ae2d8a571e03ac9c9eb76fac45af8e51"                                  //
     "30c81c46a35ce411e5fbc1191a0a52ef"                                  //
     "f69f2445df4f9b17ad2b417be66c3710",                                 //
     "601ec313775789a5b7a7f504bbf3d228"                                  //
     "f443e3ca4d62b59aca84e990cacaf5c5"                                  //
     "2b0930daa23de94ce87017ba2d84988d"                                  //
     "dfc9c58db67aada613c2dd08457941a6"},
    // From 2 blocks before the index runs out, as `openssl enc -aes-256-ctr` encrypts the same text
    // from the initial counter f0f1f2f3f4f5f6f7f8fffffffffffffe. The carry crosses 3 nonce bytes.
    {"603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4", //
     "f0f1f2f3f4f5f6f7f8ffffff",                                         //
     (sz_u64_t)0xFFFFFFFEull * STRINGZILLA_AES_BLOCK_LENGTH,             //
     "6bc1bee22e409f96e93d7e117393172a"                                  //
     "ae2d8a571e03ac9c9eb76fac45af8e51"                                  //
     "30c81c46a35ce411e5fbc1191a0a52ef"                                  //
     "f69f2445df4f9b17ad2b417be66c3710",                                 //
     "9e74839035a9d5c15ea8caa6f2c2ec39"                                  //
     "5bd23b31580663ecefb824eeb04a0e51"                                  //
     "180d82a62b63ba189fec632054242cb4"                                  //
     "47b2fd764e4bc3119fb425eff36fd008"},
};

/** One counter-mode backend, named so a failing check can say which one disagreed. */
struct ctr_backend_t {
    char const *name;
    sz_kernel_aes256_key_init_t key_init;
    sz_kernel_aes256_ctr_xor_t xor_bytes;
};

/** One authenticated backend, one-shot and streaming kernels alike. */
struct gcm_backend_t {
    char const *name;
    sz_kernel_aes256_gcm_key_init_t key_init;
    sz_kernel_aes256_gcm_encrypt_t encrypt;
    sz_kernel_aes256_gcm_decrypt_t decrypt;
    sz_kernel_aes256_gcm_encryptor_init_t sealer_init;
    sz_kernel_aes256_gcm_encryptor_associate_t sealer_associate;
    sz_kernel_aes256_gcm_encryptor_update_t sealer_update;
    sz_kernel_aes256_gcm_encryptor_digest_t sealer_digest;
    sz_kernel_aes256_gcm_decryptor_init_t opener_init;
    sz_kernel_aes256_gcm_decryptor_associate_t opener_associate;
    sz_kernel_aes256_gcm_decryptor_update_unverified_t opener_update;
    sz_kernel_aes256_gcm_decryptor_verify_t opener_verify;
};

/** The serial counter-mode kernels, every other backend's reference. */
inline ctr_backend_t ctr_serial_backend_() noexcept {
    return {"serial", sz_aes256_key_init_serial, sz_aes256_ctr_xor_serial};
}

/** The serial authenticated kernels, every other backend's reference. */
inline gcm_backend_t gcm_serial_backend_() noexcept {
    return {"serial",
            sz_aes256_gcm_key_init_serial,
            sz_aes256_gcm_encrypt_serial,
            sz_aes256_gcm_decrypt_serial,
            sz_aes256_gcm_encryptor_init_serial,
            sz_aes256_gcm_encryptor_associate_serial,
            sz_aes256_gcm_encryptor_update_serial,
            sz_aes256_gcm_encryptor_digest_serial,
            sz_aes256_gcm_decryptor_init_serial,
            sz_aes256_gcm_decryptor_associate_serial,
            sz_aes256_gcm_decryptor_update_unverified_serial,
            sz_aes256_gcm_decryptor_verify_serial};
}

/** Checks one counter-mode backend against a published vector, seeking to its block index. */
inline void check_ctr_unit_(ctr_backend_t const &backend, known_ctr_t const &vector) {
    sz_u8_t secret[32], nonce[12];
    std::vector<sz_u8_t> plaintext(64), expected(64), produced(64), recovered(64);
    bytes_from_hex_(vector.key_hex, secret);
    bytes_from_hex_(vector.nonce_hex, nonce);
    std::size_t const length = bytes_from_hex_(vector.plaintext_hex, plaintext.data());
    bytes_from_hex_(vector.ciphertext_hex, expected.data());

    sz_aes256_key_t key;
    expect_equal(backend.key_init(&key, secret, nullptr), sz_success_k);
    expect_equal(backend.xor_bytes(&key, nonce, vector.byte_offset, (sz_cptr_t)plaintext.data(), (sz_size_t)length,
                                   (sz_ptr_t)produced.data(), nullptr),
                 sz_success_k);
    if (std::memcmp(produced.data(), expected.data(), length) != 0)
        fail_backend_(backend.name, "counter mode ciphertext differs from NIST SP 800-38A F.5.5");

    // Counter mode is its own inverse, so the same call must walk the vector back.
    expect_equal(backend.xor_bytes(&key, nonce, vector.byte_offset, (sz_cptr_t)produced.data(), (sz_size_t)length,
                                   (sz_ptr_t)recovered.data(), nullptr),
                 sz_success_k);
    if (std::memcmp(recovered.data(), plaintext.data(), length) != 0)
        fail_backend_(backend.name, "counter mode did not recover its own plaintext");
}

/** Checks one authenticated backend on a published vector, both directions and a forged tag. */
inline void check_gcm_unit_(gcm_backend_t const &backend, known_gcm_t const &vector) {
    sz_u8_t secret[32], nonce[12], associated[64], expected_tag[16], produced_tag[16];
    std::vector<sz_u8_t> plaintext(256), expected(256), produced(256), recovered(256);
    bytes_from_hex_(vector.key_hex, secret);
    bytes_from_hex_(vector.nonce_hex, nonce);
    std::size_t const associated_length = bytes_from_hex_(vector.associated_hex, associated);
    std::size_t const length = bytes_from_hex_(vector.plaintext_hex, plaintext.data());
    bytes_from_hex_(vector.ciphertext_hex, expected.data());
    bytes_from_hex_(vector.tag_hex, expected_tag);

    sz_aes256_gcm_key_t key;
    expect_equal(backend.key_init(&key, secret, nullptr), sz_success_k);
    expect_equal(
        backend.encrypt(&key, nonce, (sz_cptr_t)associated, (sz_size_t)associated_length, (sz_cptr_t)plaintext.data(),
                        (sz_size_t)length, (sz_ptr_t)produced.data(), produced_tag, nullptr),
        sz_success_k);
    if (std::memcmp(produced.data(), expected.data(), length) != 0)
        fail_backend_(backend.name, "authenticated ciphertext differs from the published vector");
    if (std::memcmp(produced_tag, expected_tag, 16) != 0)
        fail_backend_(backend.name, "authentication tag differs from the published vector");

    // The same vector must decrypt back, and a single flipped tag bit must be refused.
    if (backend.decrypt(&key, nonce, (sz_cptr_t)associated, (sz_size_t)associated_length, (sz_cptr_t)produced.data(),
                        (sz_size_t)length, (sz_ptr_t)recovered.data(), produced_tag, nullptr) != sz_success_k)
        fail_backend_(backend.name, "a genuine tag was refused");
    if (std::memcmp(recovered.data(), plaintext.data(), length) != 0)
        fail_backend_(backend.name, "decryption did not recover the published plaintext");

    produced_tag[0] ^= 0x01;
    for (std::size_t index = 0; index != recovered.size(); ++index) recovered[index] = 0xA5;
    if (backend.decrypt(&key, nonce, (sz_cptr_t)associated, (sz_size_t)associated_length, (sz_cptr_t)produced.data(),
                        (sz_size_t)length, (sz_ptr_t)recovered.data(), produced_tag,
                        nullptr) != sz_authentication_failed_k)
        fail_backend_(backend.name, "a forged tag was accepted");
    // A caller who drops the status must not find forged plaintext waiting in the buffer.
    for (std::size_t index = 0; index != length; ++index)
        if (recovered[index] != 0) fail_backend_(backend.name, "forged plaintext survived a failed authentication");
}

/**
 *  @brief Holds one backend's counter-mode and authenticated kernels to literal expectations only.
 *
 *  The counter-mode vector is NIST SP 800-38A F.5.5 and the four authenticated vectors are cases 13
 *  through 16 of McGrew and Viega's Galois/counter mode note, the ones NIST's own validation suite
 *  is built from. Nothing here is derived by calling another backend, so no shared mistake hides.
 */
inline void check_cipher_unit_(ctr_backend_t const &ctr, gcm_backend_t const &gcm) {
    for (known_ctr_t const &vector : span_over(known_ctr_vectors_)) check_ctr_unit_(ctr, vector);
    for (known_gcm_t const &vector : span_over(known_gcm_vectors_)) check_gcm_unit_(gcm, vector);
}

/**
 *  @brief Cross-checks a counter-mode backend against a reference across lengths and seek offsets.
 *
 *  Seeking is the whole reason counter mode is exposed separately, so every offset is compared
 *  against the same bytes taken from a from-zero encryption, not just the reference backend.
 */
inline void check_ctr_equivalence_(split_mix_generator_t &generator, ctr_backend_t const &reference,
                                   ctr_backend_t const &candidate, sz_size_t inputs) {
    sz_u8_t secret[32], nonce[12];
    for (std::size_t index = 0; index != 32; ++index) secret[index] = (sz_u8_t)(index * 7 + 1);
    for (std::size_t index = 0; index != 12; ++index) nonce[index] = (sz_u8_t)(index * 5 + 2);

    sz_aes256_key_t reference_key, candidate_key;
    expect_equal(reference.key_init(&reference_key, secret, nullptr), sz_success_k);
    expect_equal(candidate.key_init(&candidate_key, secret, nullptr), sz_success_k);
    if (std::memcmp(&reference_key, &candidate_key, sizeof(reference_key)) != 0)
        fail_backend_(candidate.name, "expanded a different round-key schedule than serial");

    std::string text, from_reference, from_candidate;
    for (sz_size_t length = 0; length <= inputs; ++length) {
        text.resize(length), from_reference.resize(length), from_candidate.resize(length);
        randomize_string(generator, text);
        expect_equal(reference.xor_bytes(&reference_key, nonce, 0, text.data(), length, &from_reference[0], nullptr),
                     sz_success_k);
        expect_equal(candidate.xor_bytes(&candidate_key, nonce, 0, text.data(), length, &from_candidate[0], nullptr),
                     sz_success_k);
        if (from_reference != from_candidate) fail_backend_(candidate.name, "counter mode disagreed with serial");
    }

    // Every offset must land on the same keystream the whole-stream encryption used.
    std::size_t const span = 1024;
    std::string whole(span, '\0'), sliced;
    randomize_string(generator, whole);
    std::string whole_out(span, '\0');
    expect_equal(reference.xor_bytes(&reference_key, nonce, 0, whole.data(), span, &whole_out[0], nullptr),
                 sz_success_k);
    for (std::size_t offset = 0; offset <= 200; ++offset) {
        sliced.assign(span - offset, '\0');
        expect_equal(candidate.xor_bytes(&candidate_key, nonce, offset, whole.data() + offset, span - offset,
                                         &sliced[0], nullptr),
                     sz_success_k);
        if (std::memcmp(sliced.data(), whole_out.data() + offset, span - offset) != 0)
            fail_backend_(candidate.name, "seeking into the keystream landed on different bytes");

        // Passing one pointer for both sides is what lets a caller transform a buffer without a
        // copy. The seeked entry is the interesting one: its head block is the byte the kernel is
        // likeliest to overwrite before it has finished reading.
        std::string aliased(whole, offset, span - offset);
        expect_equal(
            candidate.xor_bytes(&candidate_key, nonce, offset, aliased.data(), span - offset, &aliased[0], nullptr),
            sz_success_k);
        if (std::memcmp(aliased.data(), whole_out.data() + offset, span - offset) != 0)
            fail_backend_(candidate.name, "counter mode in place differs from out-of-place");
    }

    // Past 2³⁶ bytes the stream goes on under the next nonce, wherever in the text that falls.
    sz_u64_t const nonce_end = (sz_u64_t)1 << 36;
    for (std::size_t kept = 0; kept <= span; kept += 1 + kept / 8) {
        sz_u64_t const offset = nonce_end * 259 - kept;
        expect_equal(reference.xor_bytes(&reference_key, nonce, offset, whole.data(), span, &whole_out[0], nullptr),
                     sz_success_k);
        sliced = whole;
        expect_equal(candidate.xor_bytes(&candidate_key, nonce, offset, sliced.data(), span, &sliced[0], nullptr),
                     sz_success_k);
        if (sliced != whole_out) fail_backend_(candidate.name, "carrying into the nonce disagreed with serial");
    }
}

/**
 *  @brief Cross-checks an authenticated backend against a reference, one-shot and in chunks.
 *  @param[in] inputs The longest message fuzzed, inclusive.
 *
 *  Also asserts the aliasing permission the header grants, which holds independently of any
 *  reference: passing one pointer for both sides reaches the bytes and the tag two pointers would,
 *  and a rejected tag still clears the buffer it was handed.
 */
inline void check_gcm_equivalence_(split_mix_generator_t &generator, gcm_backend_t const &reference,
                                   gcm_backend_t const &candidate, sz_size_t inputs) {
    sz_u8_t secret[32], nonce[12], reference_tag[16], candidate_tag[16];
    for (std::size_t index = 0; index != 32; ++index) secret[index] = (sz_u8_t)(index * 3 + 5);
    for (std::size_t index = 0; index != 12; ++index) nonce[index] = (sz_u8_t)(index + 9);

    sz_aes256_gcm_key_t reference_key, candidate_key;
    expect_equal(reference.key_init(&reference_key, secret, nullptr), sz_success_k);
    expect_equal(candidate.key_init(&candidate_key, secret, nullptr), sz_success_k);
    if (std::memcmp(&reference_key, &candidate_key, sizeof(reference_key)) != 0)
        fail_backend_(candidate.name, "expanded a different schedule or different subkey powers than serial");

    std::vector<std::size_t> const associated_lengths = {0, 1, 15, 16, 17, 40};
    std::string text, from_reference, from_candidate, associated;

    for (sz_size_t length = 0; length <= inputs; ++length) {
        text.resize(length), from_reference.resize(length), from_candidate.resize(length);
        randomize_string(generator, text);
        std::size_t const associated_length = associated_lengths[length % associated_lengths.size()];
        associated.resize(associated_length);
        randomize_string(generator, associated);

        expect_equal(reference.encrypt(&reference_key, nonce, associated.data(), (sz_size_t)associated_length,
                                       text.data(), length, &from_reference[0], reference_tag, nullptr),
                     sz_success_k);
        expect_equal(candidate.encrypt(&candidate_key, nonce, associated.data(), (sz_size_t)associated_length,
                                       text.data(), length, &from_candidate[0], candidate_tag, nullptr),
                     sz_success_k);
        if (from_reference != from_candidate) fail_backend_(candidate.name, "ciphertext disagreed with serial");
        if (std::memcmp(reference_tag, candidate_tag, 16) != 0)
            fail_backend_(candidate.name, "authentication tag disagreed with serial");

        // Decryption must recover the plaintext and report success on the genuine tag.
        std::string recovered(length, '\0');
        if (candidate.decrypt(&candidate_key, nonce, associated.data(), (sz_size_t)associated_length,
                              from_candidate.data(), length, &recovered[0], candidate_tag, nullptr) != sz_success_k)
            fail_backend_(candidate.name, "refused a tag it had just produced");
        if (recovered != text) fail_backend_(candidate.name, "decryption did not recover its own plaintext");

        // Sealing and opening inside the buffer a record arrived in is what lets a caller skip a
        // copy per message, so one pointer for both sides must reach the bytes two pointers would.
        std::string aliased = text;
        sz_u8_t aliased_tag[16];
        expect_equal(candidate.encrypt(&candidate_key, nonce, associated.data(), (sz_size_t)associated_length,
                                       aliased.data(), length, &aliased[0], aliased_tag, nullptr),
                     sz_success_k);
        if (aliased != from_candidate) fail_backend_(candidate.name, "in-place sealing differs from out-of-place");
        if (std::memcmp(aliased_tag, candidate_tag, 16) != 0)
            fail_backend_(candidate.name, "in-place sealing produced a different tag than out-of-place");

        if (candidate.decrypt(&candidate_key, nonce, associated.data(), (sz_size_t)associated_length, aliased.data(),
                              length, &aliased[0], candidate_tag, nullptr) != sz_success_k)
            fail_backend_(candidate.name, "in-place opening refused a tag it had just produced");
        if (aliased != text) fail_backend_(candidate.name, "in-place opening recovered the wrong plaintext");

        // A rejected tag clears the buffer even when that buffer is the ciphertext itself, so a
        // caller who drops the status cannot act on forged data it opened in place.
        aliased = from_candidate;
        aliased_tag[0] = (sz_u8_t)(candidate_tag[0] ^ 0x01);
        if (candidate.decrypt(&candidate_key, nonce, associated.data(), (sz_size_t)associated_length, aliased.data(),
                              length, &aliased[0], aliased_tag, nullptr) != sz_authentication_failed_k)
            fail_backend_(candidate.name, "in-place opening accepted a forged tag");
        for (std::size_t index = 0; index != length; ++index)
            if (aliased[index] != 0) fail_backend_(candidate.name, "forged plaintext survived opening in place");
    }

    // A chunk boundary must be invisible: the keystream block, the hash block, and the
    // associated-data tail all straddle it, and the associated data is chunked on its own rhythm
    // rather than the text's.
    std::size_t const streamed_length = 512, streamed_associated_length = 37;
    text.resize(streamed_length);
    randomize_string(generator, text);
    associated.resize(streamed_associated_length);
    randomize_string(generator, associated);
    from_reference.assign(streamed_length, '\0');
    expect_equal(reference.encrypt(&reference_key, nonce, associated.data(), (sz_size_t)streamed_associated_length,
                                   text.data(), streamed_length, &from_reference[0], reference_tag, nullptr),
                 sz_success_k);
    for (std::size_t chunk = 1; chunk <= 40; ++chunk) {
        std::string streamed(streamed_length, '\0');
        sz_aes256_gcm_encryptor_t encryptor;
        expect_equal(candidate.sealer_init(&encryptor, &candidate_key, nonce, nullptr), sz_success_k);
        for (std::size_t offset = 0; offset < streamed_associated_length; offset += chunk) {
            std::size_t const taken = streamed_associated_length - offset < chunk ? streamed_associated_length - offset
                                                                                  : chunk;
            expect_equal(candidate.sealer_associate(&encryptor, associated.data() + offset, (sz_size_t)taken, nullptr),
                         sz_success_k);
        }
        for (std::size_t offset = 0; offset < streamed_length; offset += chunk) {
            std::size_t const taken = streamed_length - offset < chunk ? streamed_length - offset : chunk;
            expect_equal(
                candidate.sealer_update(&encryptor, text.data() + offset, (sz_size_t)taken, &streamed[offset], nullptr),
                sz_success_k);
        }
        expect_equal(candidate.sealer_digest(&encryptor, candidate_tag, nullptr), sz_success_k);
        if (streamed != from_reference) fail_backend_(candidate.name, "chunked sealing differs from one-shot");
        if (std::memcmp(reference_tag, candidate_tag, 16) != 0)
            fail_backend_(candidate.name, "chunked sealing produced a different tag than one-shot");

        // The opposite direction is a separate type, so it needs its own pass over the chunking.
        std::string reopened(streamed_length, '\0');
        sz_aes256_gcm_decryptor_t decryptor;
        expect_equal(candidate.opener_init(&decryptor, &candidate_key, nonce, nullptr), sz_success_k);
        for (std::size_t offset = 0; offset < streamed_associated_length; offset += chunk) {
            std::size_t const taken = streamed_associated_length - offset < chunk ? streamed_associated_length - offset
                                                                                  : chunk;
            expect_equal(candidate.opener_associate(&decryptor, associated.data() + offset, (sz_size_t)taken, nullptr),
                         sz_success_k);
        }
        for (std::size_t offset = 0; offset < streamed_length; offset += chunk) {
            std::size_t const taken = streamed_length - offset < chunk ? streamed_length - offset : chunk;
            expect_equal(candidate.opener_update(&decryptor, from_reference.data() + offset, (sz_size_t)taken,
                                                 &reopened[offset], nullptr),
                         sz_success_k);
        }
        if (reopened != text) fail_backend_(candidate.name, "chunked opening did not recover the plaintext");
        if (candidate.opener_verify(&decryptor, reference_tag, nullptr) != sz_success_k)
            fail_backend_(candidate.name, "chunked opening refused a genuine tag");

        // The streaming entries carry the same aliasing permission, and their mid-chunk resume path
        // is where a kernel is likeliest to read a byte it has already overwritten.
        std::string aliased = text;
        sz_aes256_gcm_encryptor_t aliasing_encryptor;
        expect_equal(candidate.sealer_init(&aliasing_encryptor, &candidate_key, nonce, nullptr), sz_success_k);
        expect_equal(candidate.sealer_associate(&aliasing_encryptor, associated.data(),
                                                (sz_size_t)streamed_associated_length, nullptr),
                     sz_success_k);
        for (std::size_t offset = 0; offset < streamed_length; offset += chunk) {
            std::size_t const taken = streamed_length - offset < chunk ? streamed_length - offset : chunk;
            expect_equal(candidate.sealer_update(&aliasing_encryptor, aliased.data() + offset, (sz_size_t)taken,
                                                 &aliased[offset], nullptr),
                         sz_success_k);
        }
        expect_equal(candidate.sealer_digest(&aliasing_encryptor, candidate_tag, nullptr), sz_success_k);
        if (aliased != from_reference) fail_backend_(candidate.name, "chunked sealing in place differs from one-shot");
        if (std::memcmp(reference_tag, candidate_tag, 16) != 0)
            fail_backend_(candidate.name, "chunked sealing in place produced a different tag");

        sz_aes256_gcm_decryptor_t aliasing_decryptor;
        expect_equal(candidate.opener_init(&aliasing_decryptor, &candidate_key, nonce, nullptr), sz_success_k);
        expect_equal(candidate.opener_associate(&aliasing_decryptor, associated.data(),
                                                (sz_size_t)streamed_associated_length, nullptr),
                     sz_success_k);
        for (std::size_t offset = 0; offset < streamed_length; offset += chunk) {
            std::size_t const taken = streamed_length - offset < chunk ? streamed_length - offset : chunk;
            expect_equal(candidate.opener_update(&aliasing_decryptor, aliased.data() + offset, (sz_size_t)taken,
                                                 &aliased[offset], nullptr),
                         sz_success_k);
        }
        if (aliased != text) fail_backend_(candidate.name, "chunked opening in place did not recover the plaintext");
        if (candidate.opener_verify(&aliasing_decryptor, reference_tag, nullptr) != sz_success_k)
            fail_backend_(candidate.name, "chunked opening in place refused a genuine tag");
    }

    // Associated data cannot follow the message, nor anything the tag. Two tags over one growing
    // message would solve for the hash subkey, so the first one ends it.
    std::string const chunk(32, 'a');
    std::string kept(32, 'b');
    sz_aes256_gcm_encryptor_t encryptor;
    sz_aes256_gcm_decryptor_t decryptor;
    sz_u8_t first_tag[16], second_tag[16];
    expect_equal(candidate.sealer_init(&encryptor, &candidate_key, nonce, nullptr), sz_success_k);
    expect_equal(candidate.opener_init(&decryptor, &candidate_key, nonce, nullptr), sz_success_k);
    expect_equal(candidate.sealer_associate(&encryptor, chunk.data(), 5, nullptr), sz_success_k);
    expect_equal(candidate.opener_associate(&decryptor, chunk.data(), 5, nullptr), sz_success_k);
    expect_equal(candidate.sealer_update(&encryptor, chunk.data(), 21, &kept[0], nullptr), sz_success_k);
    expect_equal(candidate.opener_update(&decryptor, kept.data(), 21, &kept[0], nullptr), sz_success_k);
    expect_equal(candidate.sealer_associate(&encryptor, chunk.data(), 1, nullptr), sz_unexpected_dimensions_k);
    expect_equal(candidate.opener_associate(&decryptor, chunk.data(), 1, nullptr), sz_unexpected_dimensions_k);
    expect_equal(candidate.sealer_digest(&encryptor, first_tag, nullptr), sz_success_k);
    expect_equal(candidate.sealer_update(&encryptor, chunk.data(), 1, &kept[0], nullptr), sz_overflow_risk_k);
    expect_equal(candidate.sealer_digest(&encryptor, second_tag, nullptr), sz_overflow_risk_k);
    expect_equal(candidate.opener_verify(&decryptor, first_tag, nullptr), sz_success_k);

    // The tag also ends a message of associated data alone.
    expect_equal(candidate.sealer_init(&encryptor, &candidate_key, nonce, nullptr), sz_success_k);
    expect_equal(candidate.sealer_associate(&encryptor, chunk.data(), 5, nullptr), sz_success_k);
    expect_equal(candidate.sealer_digest(&encryptor, first_tag, nullptr), sz_success_k);
    expect_equal(candidate.sealer_associate(&encryptor, chunk.data(), 1, nullptr), sz_unexpected_dimensions_k);

    // One nonce seals 2³⁶ − 32 bytes over all its chunks, reached here by presetting the total.
    sz_u64_t const message_end = ((sz_u64_t)1 << 36) - 32;
    expect_equal(candidate.sealer_init(&encryptor, &candidate_key, nonce, nullptr), sz_success_k);
    expect_equal(candidate.opener_init(&decryptor, &candidate_key, nonce, nullptr), sz_success_k);
    encryptor.state.text_length = decryptor.state.text_length = message_end - 32;
    expect_equal(candidate.sealer_update(&encryptor, chunk.data(), 32, &kept[0], nullptr), sz_success_k);
    expect_equal(candidate.opener_update(&decryptor, chunk.data(), 32, &kept[0], nullptr), sz_success_k);
    std::string const served = kept;
    sz_aes256_gcm_encryptor_t const full_encryptor = encryptor;
    sz_aes256_gcm_decryptor_t const full_decryptor = decryptor;
    expect_equal(candidate.sealer_update(&encryptor, chunk.data(), 1, &kept[0], nullptr), sz_overflow_risk_k);
    expect_equal(candidate.opener_update(&decryptor, chunk.data(), 1, &kept[0], nullptr), sz_overflow_risk_k);
    if (std::memcmp(&encryptor, &full_encryptor, sizeof(encryptor)) != 0 ||
        std::memcmp(&decryptor, &full_decryptor, sizeof(decryptor)) != 0)
        fail_backend_(candidate.name, "a refused chunk past the message limit changed its state");

    // A refused one-shot call touches no bytes, so a short buffer can claim an excessive length.
    if constexpr (sizeof(sz_size_t) == 8) {
        sz_u8_t tag[16] = {0};
        sz_size_t const excessive = (sz_size_t)(message_end + 1);
        expect_equal(
            candidate.encrypt(&candidate_key, nonce, nullptr, 0, chunk.data(), excessive, &kept[0], tag, nullptr),
            sz_overflow_risk_k);
        expect_equal(
            candidate.decrypt(&candidate_key, nonce, nullptr, 0, chunk.data(), excessive, &kept[0], tag, nullptr),
            sz_overflow_risk_k);
    }
    if (kept != served) fail_backend_(candidate.name, "a refused call past the message limit wrote its target");
}

/**
 *  @brief Holds one capability's counter-mode and authenticated kernels to serial's, byte for byte.
 *
 *  Serial is the reference for everything, itself included: running it against itself catches a
 *  streaming path that disagrees with its own one-shot kernel. Each length sweeps a fresh buffer,
 *  so the work grows with the square of the count.
 */
inline void check_cipher_equivalence_(split_mix_generator_t &generator, ctr_backend_t const &ctr,
                                      gcm_backend_t const &gcm) {
    sz_size_t const inputs = (sz_size_t)iterations_quadratic(160);
    check_ctr_equivalence_(generator, ctr_serial_backend_(), ctr, inputs);
    check_gcm_equivalence_(generator, gcm_serial_backend_(), gcm, inputs);
}

#pragma endregion Cipher

#pragma region Sort

/** One backend's byte and uncased arg-sort kernels. */
struct sort_backend_t {
    char const *name;
    sz_kernel_sort_order_t sort_order;
    sz_kernel_sort_order_t sort_uncased_order;
};

/** Runs one arg-sort kernel over @c strings, asserting the permutation matches @c expected. */
inline void check_sort_order_(sz_kernel_sort_order_t sort_order, sz_strings_view_t const *strings,
                              std::vector<sz_size_t> const &expected) {
    std::vector<sz_size_t> order(expected.size());
    handle_checked_heap_t heap;
    expect_equal(sort_order(strings, 0, sz_false_k, order.data(), &heap.allocator, nullptr), sz_success_k,
                 "Kernel call failed");
    expect_equal(heap.live_allocations, 0);
    expect_equal(order, expected);
}

/** Holds one backend to known orders: {"banana","apple","cherry"} sorts bytewise to {1, 0, 2}, and
 *  {"Banana","apple"} case-folds to {"banana","apple"}, ordering them {1, 0}. */
inline void check_sort_unit_(sort_backend_t const &backend) {
    std::vector<std::string> const fruits = {"banana", "apple", "cherry"};
    sz_strings_view_t const fruits_strings = strings_from_(fruits);
    check_sort_order_(backend.sort_order, &fruits_strings, {1u, 0u, 2u});
    std::string payload;
    std::vector<sz_u32_t> offsets;
    sz_strings_view_t const fruits_tape = strings_tape_from_(fruits, payload, offsets);
    check_sort_order_(backend.sort_order, &fruits_tape, {1u, 0u, 2u});

    std::vector<std::string> const words = {"Banana", "apple"};
    sz_strings_view_t const words_strings = strings_from_(words);
    check_sort_order_(backend.sort_uncased_order, &words_strings, {1u, 0u});
}

/**
 *  @brief Degenerate collections for one backend's arg-sorts, whose output must stay a permutation.
 *
 *  An empty collection, a single element, and one where every string is identical each have a
 *  defensible answer, and what is asserted here is the shape of the reply rather than its order:
 *  the output must be a permutation of the input indices, every index present exactly once. An
 *  all-equal input is the one that catches a comparator returning a strict order where it should
 *  report a tie, since any ordering of it looks sorted and only the permutation property fails.
 */
inline void check_sort_safety_(sort_backend_t const &backend) {
    auto check_is_permutation_ = [&](sz_kernel_sort_order_t sort_order, std::vector<std::string> const &input) {
        sz_strings_view_t const strings = strings_from_(input);
        std::vector<sz_size_t> order(input.size());
        handle_checked_heap_t heap;
        expect_equal(sort_order(&strings, 0, sz_false_k, order.data(), &heap.allocator, nullptr), sz_success_k,
                     "Kernel call failed");
        expect_equal(heap.live_allocations, 0);
        std::vector<bool> seen(input.size(), false);
        for (sz_size_t const index : order) {
            if ((std::size_t)index >= input.size() || seen[(std::size_t)index]) {
                fmt::println(stderr, "{}: sort_order produced {} for a {}-element input", backend.name,
                             (std::size_t)index >= input.size() ? "an out-of-range index" : "a repeated index",
                             input.size());
                expect_true(false, "A sort's output must be a permutation of the input indices");
            }
            seen[(std::size_t)index] = true;
        }
    };

    std::vector<std::string> degenerate_inputs[] = {
        std::vector<std::string> {},                                  // Empty collection
        std::vector<std::string> {"only"},                            // One element
        std::vector<std::string>(17, "same"),                         // All equal, so only the shape can fail
        std::vector<std::string>(129, "same"),                        // Past the insertion-sort cutover, still equal
        std::vector<std::string> {"", "a", "", "aa", "a", "", "aaa"}, // Empty strings and prefixes, tied by length
    };
    // Differing only past an embedded NUL, which a length-truncating comparison would call equal.
    std::vector<std::string> embedded;
    embedded.push_back(std::string("a\0b", 3));
    embedded.push_back(std::string("a\0a", 3));

    for (sz_kernel_sort_order_t sort_order : {backend.sort_order, backend.sort_uncased_order}) {
        for (std::vector<std::string> const &input : span_over(degenerate_inputs))
            check_is_permutation_(sort_order, input);
        check_is_permutation_(sort_order, embedded);
    }
}

/**
 *  @brief Demands a candidate sort backend produce results identical to serial.
 *
 *  Both the byte and uncased arg-sorts are @b stable, so for any input the permutation is unique -
 *  the candidate and reference @c order arrays must match exactly across the ascending, descending,
 *  and top-K modes. Four repetitions at scale 1.0, one per top-K mode.
 */
inline void check_sort_equivalence_(split_mix_generator_t &generator, sort_backend_t const &candidate) {
    std::size_t const repetition_count = scaled_iterations(4);
    sort_backend_t const reference {"serial", sz_sort_order_serial, sz_sort_uncased_order_serial};

    handle_checked_heap_t heap;

    // Each repetition draws fresh random datasets and covers one top-K mode, so a larger count
    // widens the fuzzing coverage rather than enlarging a fixed dataset. The datasets span the
    // vectorized block, the scalar tail, and the slack-region boundaries, and the largest crosses
    // into the large-input partitioning path.
    for (std::size_t repetition = 0; repetition < repetition_count; ++repetition) {
        std::vector<std::vector<std::string>> datasets;
        for (std::size_t full_count : {33u, 64u, 100u, 1000u, 5000u, 100000u}) {
            // Only the repetition count rides the multiplier; scaling the sizes too would make the
            // dial multiplicative, so a 10x run would cost a hundredfold. Never below 33, so the
            // QuickSort partition rather than the insertion-sort fallback keeps running.
            std::size_t const count = max_of<std::size_t>(33, full_count);
            // Short strings over a tiny alphabet, so many exact duplicates fill the equal region.
            std::vector<std::string> fixed_dups;
            for (std::size_t i = 0; i < count; ++i) fixed_dups.push_back(random_string(generator, i % 5, "ab"));
            datasets.push_back(fixed_dups);
            std::vector<std::string> varied; // Longer, common-prefix strings => deep pgram recursion.
            for (std::size_t i = 0; i < count; ++i) varied.push_back(random_string(generator, 6 + i % 40, "abc"));
            datasets.push_back(varied);
        }
        { // Deterministic mixed-case / multi-script set so the uncased path sees real folds.
            char const *seed[] = {"Apple",   "apple",  "BANANA", "banana", "Straße",
                                  "STRASSE", "Привет", "ПРИВЕТ", "Ab",     "aB"};
            std::vector<std::string> mixed;
            for (std::size_t r = 0; r < 50; ++r)
                for (char const *word : seed) mixed.push_back(word);
            std::shuffle(mixed.begin(), mixed.end(), generator);
            datasets.push_back(mixed);
        }
        { // A shared prefix spanning dozens of pgram windows, decided only at the tail.
            std::vector<std::string> shared_prefix;
            for (std::size_t i = 0; i < 33; ++i) shared_prefix.push_back(std::string(400, 'a') + std::to_string(i));
            datasets.push_back(shared_prefix);
        }

        for (std::size_t dataset_index = 0; dataset_index != datasets.size(); ++dataset_index) {
            std::vector<std::string> const &dataset = datasets[dataset_index];
            std::size_t const count = dataset.size();
            sz_strings_view_t const accessed = strings_from_(dataset);
            // Every other dataset reaches the candidate as a tape, so both layouts meet every tier.
            std::string payload;
            std::vector<sz_u32_t> offsets;
            sz_strings_view_t const taped = strings_tape_from_(dataset, payload, offsets);
            sz_strings_view_t const &strings = dataset_index % 2 ? taped : accessed;

            std::vector<sz_size_t> order_reference(count), order_candidate(count);
            sz_size_t const top_modes[] = {0, 1, (sz_size_t)(count / 3), (sz_size_t)count};
            sz_size_t const top = top_modes[repetition % 4];
            for (sz_bool_t reverse : {sz_false_k, sz_true_k}) {
                std::size_t const head = (top != 0 && top < count) ? top : count;

                // Byte arg-sort is stable, so the permutations must match exactly over the prefix.
                expect_equal(
                    reference.sort_order(&accessed, top, reverse, order_reference.data(), &heap.allocator, nullptr),
                    sz_success_k);
                expect_equal(
                    candidate.sort_order(&strings, top, reverse, order_candidate.data(), &heap.allocator, nullptr),
                    sz_success_k);
                for (std::size_t i = 0; i < head; ++i)
                    expect_equal(order_reference[i], order_candidate[i], "SIMD byte arg-sort disagrees with serial");

                // Uncased arg-sort: also stable, same exact-match requirement.
                expect_equal(reference.sort_uncased_order(&accessed, top, reverse, order_reference.data(),
                                                          &heap.allocator, nullptr),
                             sz_success_k);
                expect_equal(candidate.sort_uncased_order(&strings, top, reverse, order_candidate.data(),
                                                          &heap.allocator, nullptr),
                             sz_success_k);
                for (std::size_t i = 0; i < head; ++i)
                    expect_equal(order_reference[i], order_candidate[i], "SIMD uncased arg-sort disagrees with serial");
            }
        }
    }
    expect_equal(heap.live_allocations, 0);
}

#pragma endregion Sort

#pragma region Intersect

/** One matched pair from an intersection: @c first_index into the first collection, @c second_index
 *  into the second. */
struct intersect_match_t {
    std::size_t first_index;
    std::size_t second_index;

    bool operator<(intersect_match_t const &other) const noexcept {
        return first_index != other.first_index ? first_index < other.first_index : second_index < other.second_index;
    }
    bool operator==(intersect_match_t const &other) const noexcept {
        return first_index == other.first_index && second_index == other.second_index;
    }
};

/** Runs one intersect kernel over both inputs, the first as an accessor and then as a tape, and
 *  compares the matched index pairs as a set, since their order is unspecified. */
inline void check_intersect_pairs_(sz_kernel_intersect_t intersect, std::vector<std::string> const &first,
                                   std::vector<std::string> const &second,
                                   std::set<intersect_match_t> const &expected_pairs) {
    std::string payload;
    std::vector<sz_u32_t> offsets;
    sz_strings_view_t const first_layouts[] = {strings_from_(first), strings_tape_from_(first, payload, offsets)};
    sz_strings_view_t const second_strings = strings_from_(second);
    sz_size_t const capacity = min_of(first.size(), second.size());
    for (sz_strings_view_t const &first_strings : first_layouts) {
        std::vector<sz_size_t> first_positions(capacity), second_positions(capacity);
        sz_size_t intersection_count = 0;
        handle_checked_heap_t heap;
        expect_equal(intersect(&first_strings, &second_strings, 0u, &intersection_count, //
                               first_positions.data(), second_positions.data(), &heap.allocator, nullptr),
                     sz_success_k, "Kernel call failed");
        expect_equal(heap.live_allocations, 0);
        expect_equal(intersection_count, expected_pairs.size(), "Kernel reported the wrong intersection size");
        std::set<intersect_match_t> produced;
        for (sz_size_t index = 0; index != intersection_count; ++index)
            produced.insert({(std::size_t)first_positions[index], (std::size_t)second_positions[index]});
        expect_equal(produced, expected_pairs);
    }
}

/** Holds one intersect kernel to known pairs: a shared pair of fruits, an identity, a reversal, and
 *  two sets sharing a prefix. */
inline void check_intersect_unit_(sz_kernel_intersect_t intersect) {
    // Banana sits at (1, 2) and cherry at (2, 0).
    check_intersect_pairs_(intersect, std::vector<std::string> {"apple", "banana", "cherry"},
                           std::vector<std::string> {"cherry", "date", "banana"}, {{1u, 2u}, {2u, 0u}});
    std::vector<std::string> const abcd {"a", "b", "c", "d"}, dcba {"d", "c", "b", "a"}, abs {"a", "b", "s"};
    check_intersect_pairs_(intersect, abcd, abcd, {{0u, 0u}, {1u, 1u}, {2u, 2u}, {3u, 3u}});
    check_intersect_pairs_(intersect, abcd, dcba, {{0u, 3u}, {1u, 2u}, {2u, 1u}, {3u, 0u}});
    check_intersect_pairs_(intersect, abcd, abs, {{0u, 0u}, {1u, 1u}});
}

#pragma endregion Intersect

#pragma region Levenshtein

/** Textbook O(n · m) Levenshtein over any symbol sequence, the oracle every backend is held to. */
template <typename symbols_type_>
std::size_t levenshtein_reference_(symbols_type_ const &first, symbols_type_ const &second) {
    std::vector<std::size_t> previous(second.size() + 1), current(second.size() + 1);
    for (std::size_t second_position = 0; second_position <= second.size(); ++second_position)
        previous[second_position] = second_position;
    for (std::size_t first_position = 1; first_position <= first.size(); ++first_position) {
        current[0] = first_position;
        for (std::size_t second_position = 1; second_position <= second.size(); ++second_position) {
            std::size_t const substitution = previous[second_position - 1] +
                                             (first[first_position - 1] != second[second_position - 1]);
            current[second_position] = min_of(min_of(previous[second_position] + 1, current[second_position - 1] + 1),
                                              substitution);
        }
        std::swap(previous, current);
    }
    return previous[second.size()];
}

/** Whether the @p length bytes at @p bytes begin some well-formed rune: a completion by
 *  continuation bytes, one from each range a lead constrains them to, decodes past them. */
inline bool levenshtein_rune_prefix_(char const *bytes, std::size_t length) {
    unsigned char const continuations[] = {0x80, 0x90, 0xA0, 0xBF};
    for (std::size_t completion = 0; completion != 64; ++completion) {
        char padded[4] = {bytes[0]};
        for (std::size_t index = 1; index != 4; ++index)
            padded[index] = index < length ? bytes[index]
                                           : static_cast<char>(continuations[(completion >> (2 * (index - 1))) & 3]);
        sz_rune_t rune;
        sz_rune_length_t const consumed = sz_rune_decode(padded, padded + 4, &rune);
        if (consumed != sz_rune_invalid_k && static_cast<std::size_t>(consumed) > length) return true;
    }
    return false;
}

/** The rune sequence the UTF-8 entries score, decoded here on the rune codec alone so the oracle
 *  shares nothing with the kernel: a maximal ill-formed subpart, the longest run of bytes still
 *  beginning some well-formed rune, is one @c U+FFFD. */
inline std::u32string levenshtein_runes_(std::string const &text) {
    std::u32string runes;
    for (std::size_t position = 0; position < text.size();) {
        sz_rune_t rune;
        sz_rune_length_t const consumed = sz_rune_decode(text.data() + position, text.data() + text.size(), &rune);
        if (consumed != sz_rune_invalid_k) {
            runes.push_back(rune), position += consumed;
            continue;
        }
        std::size_t subpart = 1;
        while (position + subpart < text.size() && levenshtein_rune_prefix_(text.data() + position, subpart + 1))
            ++subpart;
        runes.push_back(sz_rune_replacement_k), position += subpart;
    }
    return runes;
}

/** One backend's engine builder and the cross-product verb it then scores. */
struct levenshtein_backend_t {

    /** The row's spelling, for @ref fail_backend_ and the log. */
    char const *name;

    /** Prepares a batch of queries, over bytes or over runes. */
    sz_kernel_levenshtein_engine_init_t init;

    /** The verb, over bytes or over runes as the engine was built. */
    sz_kernel_levenshtein_distances_t distances;

    /** The verb sizing the workspace @c distances takes. */
    sz_kernel_levenshtein_distances_workspace_t workspace;
};

/** An engine a case prepared, freed when the case is done with it, over the C struct alone. */
struct levenshtein_prepared_t {
    sz_levenshtein_engine_t raw {};

    levenshtein_prepared_t() noexcept = default;
    levenshtein_prepared_t(levenshtein_prepared_t &&other) noexcept : raw(std::exchange(other.raw, {})) {}
    levenshtein_prepared_t &operator=(levenshtein_prepared_t &&other) noexcept {
        std::swap(raw, other.raw);
        return *this;
    }
    ~levenshtein_prepared_t() noexcept { sz_levenshtein_engine_free(&raw, nullptr); }
};

/** Scores @p candidates through @p backend in a workspace of exactly the smallest bytes its sizing
 *  verb reports for them, after checking that a null one, one 8 bytes off the default alignment
 *  and, as the sizing assumes the round orders the candidates itself, without an @p order a byte
 *  less are refused. */
inline sz_status_t levenshtein_scored_(levenshtein_backend_t const &backend, sz_levenshtein_engine_t const *engine,
                                       sz_strings_view_t const *candidates, sz_size_t const *symbol_counts,
                                       sz_size_t const *order, sz_size_t bound, sz_size_t *distances,
                                       sz_size_t distances_stride) {
    sz_size_t candidates_bytes = 0;
    sz_workspace_t needed {};
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t index = 0; index != candidates->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(candidates, index, views);
        candidates_bytes += views[index % sz_strings_block_views_k].length;
    }
    if (backend.workspace(engine, candidates->count, candidates_bytes, &needed, nullptr) != sz_success_k)
        fail_backend_(backend.name, "the workspace of a well-formed batch could not be sized");
    if (needed.device.smallest_bytes > needed.device.fastest_bytes)
        fail_backend_(backend.name, "the smallest workspace exceeds the fastest");
    sz_size_t const workspace_bytes = needed.device.smallest_bytes;
    heap_vector<sz_byte_t> workspace = filled_vector(workspace_bytes + 8, {}, heap_allocator_<sz_byte_t>());
    if (engine->count && candidates->count && distances_stride >= candidates->count * sizeof(sz_size_t)) {
        sz_byte_t *const misaligned = workspace.data() + 8;
        for (auto const &[pointer, bytes] :
             {std::pair<void *, sz_size_t> {workspace.data(), order ? 0 : workspace_bytes - 1},
              std::pair<void *, sz_size_t> {nullptr, workspace_bytes}})
            if (backend.distances(engine, candidates, symbol_counts, order, bound, distances, distances_stride, pointer,
                                  bytes, nullptr) != sz_unexpected_dimensions_k)
                fail_backend_(backend.name, "a null or short workspace was not refused");
        if (backend.distances(engine, candidates, symbol_counts, order, bound, distances, distances_stride, misaligned,
                              workspace_bytes, nullptr) != sz_misaligned_k)
            fail_backend_(backend.name, "a workspace off the default alignment was not refused");
    }
    return backend.distances(engine, candidates, symbol_counts, order, bound, distances, distances_stride,
                             workspace.data(), workspace_bytes, nullptr);
}

/** The serial builder and verbs, which every other backend is held to. */
inline constexpr levenshtein_backend_t levenshtein_serial_ {"serial", sz_levenshtein_engine_init_serial,
                                                            sz_levenshtein_distances_serial,
                                                            sz_levenshtein_distances_workspace_serial};

/** Prepares @p queries through the builder of @p backend from @p heap, failing it on a refusal. */
inline levenshtein_prepared_t levenshtein_prepare_(levenshtein_backend_t const &backend, handle_checked_heap_t &heap,
                                                   sz_strings_view_t const &queries, sz_levenshtein_symbol_t symbol) {
    levenshtein_prepared_t prepared;
    if (backend.init(&prepared.raw, &queries, symbol, &heap.allocator, nullptr) != sz_success_k)
        fail_backend_(backend.name, "the builder refused a well-formed batch of queries");
    return prepared;
}

/** Runs @p queries against @p candidates through @p backend, asserting the matrix matches
 *  @p expected, which is @b [queries, candidates] row-major. */
inline void check_levenshtein_distances_(levenshtein_backend_t const &backend, std::vector<std::string> const &queries,
                                         std::vector<std::string> const &candidates,
                                         std::vector<sz_size_t> const &expected, sz_levenshtein_symbol_t symbol) {
    sz_strings_view_t const query_strings = strings_from_(queries);
    sz_strings_view_t const candidate_strings = strings_from_(candidates);
    handle_checked_heap_t heap;
    levenshtein_prepared_t prepared = levenshtein_prepare_(backend, heap, query_strings, symbol);
    std::vector<sz_size_t> computed(queries.size() * candidates.size(), STRINGZILLA_SIZE_MAX);
    if (levenshtein_scored_(backend, &prepared.raw, &candidate_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                            computed.data(), candidates.size() * sizeof(sz_size_t)) != sz_success_k)
        fail_backend_(backend.name, "the cross-product verb refused a well-formed batch");
    if (computed != expected)
        fail_backend_(backend.name, "the cross-product distances differ from the expected answers");

    // Bounded rounds through the same engine, each candidate within, at or past some bound, half of
    // them in the caller's reversed order with its symbol counts, which change no distance.
    std::vector<sz_size_t> symbol_counts(candidates.size()), reversed(candidates.size());
    for (std::size_t index = 0; index != candidates.size(); ++index) {
        symbol_counts[index] = symbol == sz_levenshtein_bytes_k ? candidates[index].size()
                                                                : levenshtein_runes_(candidates[index]).size();
        reversed[index] = candidates.size() - 1 - index;
    }
    for (sz_size_t const bound : {(sz_size_t)0, (sz_size_t)1, (sz_size_t)2, (sz_size_t)3, (sz_size_t)8, (sz_size_t)64,
                                  STRINGZILLA_SIZE_MAX - 1})
        for (sz_size_t const *order :
             {static_cast<sz_size_t const *>(nullptr), static_cast<sz_size_t const *>(reversed.data())}) {
            computed.assign(expected.size(), STRINGZILLA_SIZE_MAX);
            if (levenshtein_scored_(backend, &prepared.raw, &candidate_strings, order ? symbol_counts.data() : nullptr,
                                    order, bound, computed.data(),
                                    candidates.size() * sizeof(sz_size_t)) != sz_success_k)
                fail_backend_(backend.name, "the cross-product verb refused a bounded batch");
            for (std::size_t cell = 0; cell != expected.size(); ++cell)
                if (computed[cell] != (expected[cell] > bound ? bound + 1 : expected[cell]))
                    fail_backend_(backend.name, "a bounded distance is not exact within its bound or bound+1 past it");
        }
    prepared = {};
    expect_equal(heap.live_allocations, 0);
}

/** Runs @p queries against @p candidates through @p backend, byte-level and rune-level alike,
 *  against the given answers. */
inline void check_levenshtein_expected_(levenshtein_backend_t const &backend, std::vector<std::string> const &queries,
                                        std::vector<std::string> const &candidates,
                                        std::vector<sz_size_t> const &expected_bytes,
                                        std::vector<sz_size_t> const &expected_runes) {
    check_levenshtein_distances_(backend, queries, candidates, expected_bytes, sz_levenshtein_bytes_k);
    check_levenshtein_distances_(backend, queries, candidates, expected_runes, sz_levenshtein_runes_k);
}

/** Runs @p queries against @p candidates through @p backend, each symbol kind by its oracle. */
inline void check_levenshtein_case_(levenshtein_backend_t const &backend, std::vector<std::string> const &queries,
                                    std::vector<std::string> const &candidates) {
    std::vector<sz_size_t> expected_bytes, expected_runes;
    for (std::string const &query : queries) {
        std::u32string const query_runes = levenshtein_runes_(query);
        for (std::string const &candidate : candidates) {
            expected_bytes.push_back(levenshtein_reference_(query, candidate));
            expected_runes.push_back(levenshtein_reference_(query_runes, levenshtein_runes_(candidate)));
        }
    }
    check_levenshtein_expected_(backend, queries, candidates, expected_bytes, expected_runes);
}

/** One candidate and the literal distances it must score against the query, in bytes and runes. */
struct levenshtein_known_t {
    std::string candidate;
    sz_size_t bytes;
    sz_size_t runes;
};

/** Runs one query against its known candidates through @p backend. */
inline void check_levenshtein_known_(levenshtein_backend_t const &backend, std::string const &query,
                                     std::vector<levenshtein_known_t> const &known) {
    std::vector<std::string> candidates;
    std::vector<sz_size_t> expected_bytes, expected_runes;
    for (levenshtein_known_t const &entry : known) {
        candidates.push_back(entry.candidate);
        expected_bytes.push_back(entry.bytes);
        expected_runes.push_back(entry.runes);
    }
    check_levenshtein_expected_(backend, {query}, candidates, expected_bytes, expected_runes);
}

/** Known answers: the classic pairs, empties on either side, identity, the 64-symbol word boundary,
 *  and multi-byte runes. */
inline void check_levenshtein_unit_(levenshtein_backend_t const &backend) {
    check_levenshtein_known_(
        backend, "kitten",
        {{"sitting", 3, 3}, {"kitten", 0, 0}, {"", 6, 6}, {"k", 5, 5}, {"kittens", 1, 1}, {"mitten", 1, 1}});
    check_levenshtein_known_(backend, "flaw", {{"lawn", 2, 2}, {"flaw", 0, 0}, {"flaws", 1, 1}, {"law", 1, 1}});
    check_levenshtein_known_(backend, "", {{"", 0, 0}, {"a", 1, 1}, {"abc", 3, 3}, {std::string(300, 'x'), 300, 300}});
    check_levenshtein_known_(backend, std::string(64, 'a'),
                             {{std::string(64, 'a'), 0, 0},
                              {std::string(65, 'a'), 1, 1},
                              {std::string(63, 'a'), 1, 1},
                              {std::string(64, 'b'), 64, 64},
                              {"", 64, 64}});
    check_levenshtein_known_(
        backend, std::string(65, 'a'),
        {{std::string(65, 'a'), 0, 0}, {std::string(64, 'a'), 1, 1}, {std::string(130, 'a'), 65, 65}});
    // Multi-byte runes: one rune edit costs several byte edits, and a maximal ill-formed subpart is
    // one rune, so a truncated sequence, a broken one and its lead alone all read as one U+FFFD.
    check_levenshtein_known_(backend, "héllo",
                             {{"hello", 2, 1}, {"héllo", 0, 0}, {"h\xC3llo", 1, 1}, {"hé", 3, 3}, {"日本語", 9, 5}});
    check_levenshtein_known_(backend, "日本語",
                             {{"日本", 3, 1}, {"日本語です", 6, 2}, {"本", 6, 2}, {"", 9, 3}, {"\xFF\xFE", 9, 3}});
    check_levenshtein_known_(backend, "\xE2\x82", {{"€", 1, 1}, {"\xE2\x82\xAC", 1, 1}, {"ab", 2, 2}});
    check_levenshtein_known_(backend, "a\xE2\x82z",
                             {{"a\xE2\x82z", 0, 0},
                              {"a\xE2z", 1, 0},
                              {"a€z", 1, 1},
                              {"a\xF0\x9F\x98z", 3, 0},
                              {"\xED\xA0\x80", 4, 2},
                              {"a\xE0\x80z", 2, 1},
                              {"\xE2\x82", 2, 2}});

    // Several queries in one batch, spanning the 8-, 16-, and 64-symbol lane rungs, and more than
    // 64 candidates of mixed lengths so the round's length-bucketing order runs and scatters back.
    check_levenshtein_case_(backend, {"kitten", "sitting", "", std::string(12, 'a'), std::string(70, 'a')},
                            {"kitten", "sitting", "", "kit", std::string(12, 'b'), std::string(70, 'b')});
    std::vector<std::string> many_candidates;
    for (std::size_t index = 0; index != 72; ++index)
        many_candidates.push_back(std::string((index * 19) % 80, static_cast<char>('a' + (index % 3))));
    check_levenshtein_case_(backend, {"flaw", "0123456789ab", std::string(70, 'a')}, many_candidates);
}

/** The cross-product verb of @p backend on degenerate batches: empties on either side, both, and
 *  none survive, and a stride too narrow for one row is refused without touching the outputs. Its
 *  builder reports a refused allocation rather than handing back a half-built engine. */
inline void check_levenshtein_safety_(levenshtein_backend_t const &backend) {
    std::vector<std::string> const queries = {"kitten", ""};
    std::vector<std::string> const words = {"sitting", "kitten"};
    std::vector<std::string> const empty = {""};
    std::vector<std::string> const none;
    sz_strings_view_t const query_strings = strings_from_(queries);
    sz_strings_view_t const words_strings = strings_from_(words);
    sz_strings_view_t const empty_strings = strings_from_(empty);
    sz_strings_view_t const none_strings = strings_from_(none);
    for (sz_levenshtein_symbol_t const symbol : {sz_levenshtein_bytes_k, sz_levenshtein_runes_k}) {
        handle_checked_heap_t heap;
        levenshtein_prepared_t empty_queries = levenshtein_prepare_(backend, heap, none_strings, symbol);
        if (levenshtein_scored_(backend, &empty_queries.raw, &words_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                nullptr, 2 * sizeof(sz_size_t)) != sz_success_k)
            fail_backend_(backend.name, "an empty batch of queries was refused");
        levenshtein_prepared_t prepared = levenshtein_prepare_(backend, heap, query_strings, symbol);
        sz_size_t answers[4] = {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX};
        if (levenshtein_scored_(backend, &prepared.raw, &words_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX, answers,
                                2 * sizeof(sz_size_t)) != sz_success_k)
            fail_backend_(backend.name, "a batch holding an empty query was refused");
        if (levenshtein_scored_(backend, &prepared.raw, &empty_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX, answers,
                                1 * sizeof(sz_size_t)) != sz_success_k)
            fail_backend_(backend.name, "an empty candidate was refused");
        if (levenshtein_scored_(backend, &prepared.raw, &none_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX, answers,
                                0) != sz_success_k)
            fail_backend_(backend.name, "an empty batch of candidates was refused");
        sz_size_t narrow[4] = {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX};
        if (levenshtein_scored_(backend, &prepared.raw, &words_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX, narrow,
                                1 * sizeof(sz_size_t)) != sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "a stride too narrow for one row was not refused");
        for (sz_size_t const written : narrow)
            if (written != STRINGZILLA_SIZE_MAX)
                fail_backend_(backend.name, "a refused round still wrote the distances");
        empty_queries = {};
        prepared = {};
        expect_equal(heap.live_allocations, 0);
    }

    sz_allocator_t refusing = refusing_c_allocator();
    std::vector<std::string> const refused_queries = {"kitten", "sitting"};
    sz_strings_view_t const refused_strings = strings_from_(refused_queries);
    for (sz_levenshtein_symbol_t const symbol : {sz_levenshtein_bytes_k, sz_levenshtein_runes_k}) {
        sz_levenshtein_engine_t engine {};
        if (backend.init(&engine, &refused_strings, symbol, &refusing, nullptr) != sz_bad_alloc_k)
            fail_backend_(backend.name, "the builder did not report the refused allocation");
        if (engine.tables.host != nullptr) fail_backend_(backend.name, "a refused build still kept a block");
    }
}

/**
 *  @brief One backend against the textbook oracle over generated corpora, then against serial.
 *
 *  Query and candidate lengths sweep every 64-symbol word boundary and reach past the
 *  register-resident word tiers, on a two-letter alphabet that forces matches, on a multi-byte rune
 *  alphabet, and on full bytes. Serial is the reference for everything, itself included.
 */
inline void check_levenshtein_equivalence_(split_mix_generator_t &generator, levenshtein_backend_t const &backend) {
    std::size_t const lengths[] = {0, 1, 2, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 640, 1000};
    char const binary_alphabet[] = "ab";
    std::vector<std::string> const rune_alphabet = {"a", "é", "日", "€", "𝄞"};
    for (std::size_t query_length : lengths) {
        std::vector<std::string> candidates;
        for (std::size_t candidate_length : lengths)
            candidates.push_back(random_string(generator, candidate_length, binary_alphabet));
        std::string const query = random_string(generator, query_length, binary_alphabet);
        candidates.push_back(query);
        candidates.push_back(query.substr(0, query_length / 2));
        check_levenshtein_case_(backend, {query}, candidates);
    }
    for (std::size_t query_runes : {0, 1, 63, 64, 65, 129, 300, 640, 1000}) {
        std::vector<std::string> candidates;
        for (std::size_t candidate_runes : {0, 1, 64, 65, 200, 256, 512, 513})
            candidates.push_back(random_string(generator, candidate_runes, rune_alphabet));
        std::string const query = random_string(generator, query_runes, rune_alphabet);
        candidates.push_back(query);
        check_levenshtein_case_(backend, {query}, candidates);
    }
    // Truncated, broken, surrogate and stray sequences among runes, past every decoder's window and
    // across transposes, each maximal ill-formed subpart one rune.
    std::vector<std::string> const broken_alphabet = {"a",        "é",        "€",    "\xE2\x82", "\xF0\x9F\x98",
                                                      "\xED\xA0", "\xE0\x80", "\xC3", "\x80",     "\xFF"};
    for (std::size_t query_pieces : {1, 40, 70, 300}) {
        std::vector<std::string> candidates;
        for (std::size_t candidate_pieces : {0, 1, 31, 64, 65, 100, 257, 600})
            candidates.push_back(random_string(generator, candidate_pieces, broken_alphabet));
        std::string const query = random_string(generator, query_pieces, broken_alphabet);
        candidates.push_back(query);
        check_levenshtein_case_(backend, {query}, candidates);
    }
    // Three hundred consecutive CJK runes: more classes than a byte holds, over two table pages.
    std::string wide_query;
    for (sz_rune_t rune = 0x4E00; rune != 0x4E00 + 300; ++rune) {
        wide_query += static_cast<char>(0xE0 | (rune >> 12));
        wide_query += static_cast<char>(0x80 | ((rune >> 6) & 0x3F));
        wide_query += static_cast<char>(0x80 | (rune & 0x3F));
    }
    check_levenshtein_case_(backend, {wide_query},
                            {wide_query, wide_query.substr(0, 150), wide_query.substr(300), "abc", ""});
    // Queries holding 3 to 65 distinct bytes, the absent class beside them: either edge of every
    // width a host word's table takes, 8, 32, 64 and past it.
    for (std::size_t const distinct : {3, 7, 8, 20, 31, 32, 39, 63, 64, 65}) {
        std::string alphabet;
        for (std::size_t symbol = 0; symbol != distinct; ++symbol) alphabet += static_cast<char>('!' + symbol);
        std::string const query = alphabet + random_string(generator, 70, alphabet);
        check_levenshtein_case_(backend, {query},
                                {query, random_string(generator, 90, alphabet), random_string(generator, 40, "xyz~"),
                                 query.substr(distinct)});
    }
    check_levenshtein_case_(backend, {"abc"}, {});
    for (std::size_t round = 0; round != scaled_iterations(8); ++round) {
        std::vector<std::string> queries;
        for (std::size_t index = 0; index != 3; ++index) {
            std::size_t const query_length = std::uniform_int_distribution<std::size_t>(1, 700)(generator);
            queries.push_back(std::string(query_length, '\0'));
            randomize_string(generator, queries.back());
        }
        std::vector<std::string> candidates;
        for (std::size_t index = 0; index != 40; ++index) {
            std::string candidate(std::uniform_int_distribution<std::size_t>(0, 900)(generator), '\0');
            randomize_string(generator, candidate);
            candidates.push_back(candidate);
        }
        check_levenshtein_case_(backend, queries, candidates);
    }

    // Each tier scores the same batch with the engine it built itself.
    levenshtein_backend_t const &serial = levenshtein_serial_;
    std::vector<sz_size_t> from_reference, from_candidate;
    auto const check_against_serial = [&](std::vector<std::string> const &queries,
                                          std::vector<std::string> const &candidates) {
        sz_strings_view_t const query_strings = strings_from_(queries);
        sz_strings_view_t const candidate_strings = strings_from_(candidates);
        std::size_t const cells = queries.size() * candidates.size();
        for (sz_levenshtein_symbol_t const symbol : {sz_levenshtein_bytes_k, sz_levenshtein_runes_k}) {
            handle_checked_heap_t heap;
            levenshtein_prepared_t prepared = levenshtein_prepare_(backend, heap, query_strings, symbol);
            levenshtein_prepared_t reference = levenshtein_prepare_(serial, heap, query_strings, symbol);
            from_reference.assign(cells, STRINGZILLA_SIZE_MAX), from_candidate.assign(cells, STRINGZILLA_SIZE_MAX);
            expect_equal(
                levenshtein_scored_(serial, &reference.raw, &candidate_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                    from_reference.data(), candidates.size() * sizeof(sz_size_t)),
                sz_success_k);
            if (levenshtein_scored_(backend, &prepared.raw, &candidate_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                    from_candidate.data(), candidates.size() * sizeof(sz_size_t)) != sz_success_k)
                fail_backend_(backend.name, "a batch serial accepted was refused");
            if (from_reference != from_candidate) fail_backend_(backend.name, "distances disagreed with serial");
            prepared = {}, reference = {};
            expect_equal(heap.live_allocations, 0);
        }
    };

    // Random batches on a two-letter and a multi-byte rune alphabet, several queries in flight.
    std::vector<std::string> candidates, queries;
    for (std::size_t round = 0; round != scaled_iterations(8); ++round)
        for (char const *alphabet : {"ab", "aé日€𝄞"}) {
            randomize_strings(generator, fuzzy_config_t(alphabet, 16, 0, 900), candidates);
            queries.clear();
            for (std::size_t query = 0; query != 5; ++query) {
                std::size_t const query_length = std::uniform_int_distribution<std::size_t>(1, 700)(generator);
                queries.push_back(random_string(generator, query_length, alphabet_characters(alphabet)));
            }
            check_against_serial(queries, candidates);
        }

    // Lengths either side of every power-of-two edge up to 16384, where batches split into length
    // buckets: candidates at each, and queries from one word of an eight-class table to past the
    // register-resident words.
    candidates.assign(1, std::string());
    for (std::size_t edge = 1; edge <= 16384; edge *= 2)
        for (std::size_t const length : {edge, edge + 1}) candidates.push_back(random_string(generator, length, "ab"));
    queries.clear();
    for (std::size_t const length : {0, 64, 65, 512, 513, 1024, 1025})
        queries.push_back(random_string(generator, length, "ab"));
    check_against_serial(queries, candidates);
}

#pragma endregion Levenshtein

#pragma region Ngrams

/** One backend's N-grams kernels: the engine constructor, its two verbs each beside its workspace
 *  query, and the per-text residues and sketch kernels, null at a dispatch point. */
struct ngrams_backend_t {
    char const *name;
    sz_kernel_ngrams_engine_init_t init;
    sz_kernel_ngrams_overlaps_workspace_t overlaps_workspace;
    sz_kernel_ngrams_overlaps_t overlaps;
    sz_kernel_ngrams_sketches_workspace_t sketches_workspace;
    sz_kernel_ngrams_sketches_t sketches;
    void (*residues)(sz_cptr_t, sz_size_t, sz_size_t const *, sz_size_t, sz_f64_t *, sz_u32_t *);
    sz_status_t (*sketch)(sz_cptr_t, sz_size_t, sz_size_t const *, sz_size_t, sz_u32_t *, sz_size_t, sz_u8_t *);
};

/** A window's residue by its definition: its bytes as one big-endian integer under the prime. */
inline std::uint32_t ngrams_reference_residue_(std::string_view window) {
    std::uint64_t residue = 0;
    for (char const byte : window) residue = (residue * 256 + static_cast<unsigned char>(byte)) % 4026525731ull;
    return static_cast<std::uint32_t>(residue);
}

inline std::uint32_t ngrams_reference_mix_(std::uint32_t value) {
    value ^= value >> 16, value *= 0x7FEB352Du, value ^= value >> 15, value *= 0x846CA68Bu;
    return value ^ (value >> 16);
}

/** The @p slots bytes of the sketch of @p text by the definition in @c ngrams.h, densifying each
 *  unreached slot by a forward search over the reached ones alone. */
inline std::vector<sz_u8_t> ngrams_reference_sketch_(std::vector<sz_size_t> const &widths, std::string_view text,
                                                     std::size_t slots) {
    std::vector<std::uint32_t> ranks(slots, 0xFFFFFFFFu);
    for (sz_size_t const width : widths)
        for (std::size_t first = 0; first + width <= text.size(); ++first) {
            std::uint32_t const mixed = ngrams_reference_mix_(ngrams_reference_residue_(text.substr(first, width)) +
                                                              width);
            std::size_t const slot = static_cast<std::size_t>((static_cast<std::uint64_t>(mixed) * slots) >> 32);
            ranks[slot] = min_of(ranks[slot], ngrams_reference_mix_(mixed ^ 0x9E3779B9u));
        }
    std::vector<std::uint32_t> dense = ranks;
    for (std::size_t slot = 0; slot != slots; ++slot) {
        if (ranks[slot] != 0xFFFFFFFFu) continue;
        for (std::size_t step = 1; step < slots; ++step)
            if (ranks[(slot + step) % slots] != 0xFFFFFFFFu) {
                dense[slot] = ngrams_reference_mix_(ranks[(slot + step) % slots] + static_cast<std::uint32_t>(step));
                break;
            }
    }
    std::vector<sz_u8_t> sketch(slots);
    for (std::size_t slot = 0; slot != slots; ++slot)
        sketch[slot] = static_cast<sz_u8_t>(ngrams_reference_mix_(dense[slot]));
    return sketch;
}

/** The distinct N-grams of @p text at @p width, through @c std::set. */
inline std::set<std::string> ngrams_reference_set_(std::string const &text, std::size_t width) {
    std::set<std::string> ngrams;
    for (std::size_t first = 0; width && first + width <= text.size(); ++first)
        ngrams.insert(text.substr(first, width));
    return ngrams;
}

/** The distinct residues of @p text 's N-grams at @p width, through @c std::set: what the engine
 *  counts, as two N-grams wider than four bytes may share a residue. */
inline std::set<std::uint32_t> ngrams_reference_residues_(std::string const &text, std::size_t width) {
    std::set<std::uint32_t> residues;
    for (std::size_t first = 0; width && first + width <= text.size(); ++first)
        residues.insert(ngrams_reference_residue_(std::string_view(text).substr(first, width)));
    return residues;
}

/** The share of the distinct @p query N-grams that @p candidate holds, by residue, through
 *  @c std::set, zero where the query holds none. */
inline sz_f32_t ngrams_reference_overlap_(std::string const &query, std::string const &candidate, std::size_t width) {
    std::set<std::uint32_t> const present = ngrams_reference_residues_(candidate, width);
    std::set<std::uint32_t> const distinct = ngrams_reference_residues_(query, width);
    sz_u32_t found = 0;
    for (std::uint32_t const residue : distinct) found += (sz_u32_t)present.count(residue);
    return distinct.empty() ? 0.0f : (sz_f32_t)found / (sz_f32_t)distinct.size();
}

/** Queries, candidates and widths that one check scores together. */
struct ngrams_case_t {
    std::vector<std::string> queries, candidates;
    std::vector<std::size_t> widths;
};

/**
 *  @brief A width past both queries, against candidates whose N-grams at it open on zero bytes.
 *
 *  A zero byte leading a window leaves its residue unchanged, so <tt>"\0\0ab"</tt> at width four has the
 *  residue of <tt>"ab"</tt> at width two, and one table holds every width's N-grams. Unlike serial and the
 *  oracle, a backend probing a width past the query counts a window there.
 */
inline ngrams_case_t ngrams_past_query_case_() {
    using namespace std::string_literals;
    return {{"ab", "abc"}, {"\0\0ab"s, "\0\0bc"s, "\0abc"s, "abc", ""}, {2, 4}};
}

/** Bytes of every string of @p strings, which every workspace query sizes from. */
inline sz_size_t strings_bytes_(sz_strings_view_t const *strings) {
    sz_size_t bytes = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t index = 0; index != strings->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(strings, index, views);
        bytes += views[index % sz_strings_block_views_k].length;
    }
    return bytes;
}

/** Scores @p candidates through @p backend in a workspace of exactly the smallest bytes its
 *  sizing verb reports for them, after checking that it refuses a null one, one 8 bytes off the
 *  default alignment, and one a byte short for at most one candidate, whose length is all the
 *  bytes the query sized from. */
inline sz_status_t ngrams_overlapped_(ngrams_backend_t const &backend, sz_ngrams_engine_t const *engine,
                                      sz_strings_view_t const *candidates, sz_f32_t radius, sz_f32_t *shares,
                                      sz_size_t shares_query_stride, sz_size_t shares_candidate_stride) {
    sz_workspace_t needed {};
    if (backend.overlaps_workspace(engine, candidates->count, strings_bytes_(candidates), &needed, nullptr) !=
        sz_success_k)
        fail_backend_(backend.name, "the workspace of a well-formed batch could not be sized");
    if (needed.device.smallest_bytes > needed.device.fastest_bytes)
        fail_backend_(backend.name, "the smallest workspace exceeds the fastest");
    sz_size_t const workspace_bytes = needed.device.smallest_bytes;
    heap_vector<sz_byte_t> workspace = filled_vector(workspace_bytes + 8, {}, heap_allocator_<sz_byte_t>());
    sz_byte_t *const misaligned = workspace.data() + 8;
    if (workspace_bytes) {
        for (auto const &[pointer, bytes] :
             {std::pair<void *, sz_size_t> {workspace.data(), candidates->count <= 1 ? workspace_bytes - 1 : 0},
              std::pair<void *, sz_size_t> {nullptr, workspace_bytes}})
            if (backend.overlaps(engine, candidates, radius, shares, shares_query_stride, shares_candidate_stride,
                                 pointer, bytes, nullptr) != sz_unexpected_dimensions_k)
                fail_backend_(backend.name, "a null or short workspace was not refused");
    }
    sz_status_t const off = workspace_bytes
                                ? backend.overlaps(engine, candidates, radius, shares, shares_query_stride,
                                                   shares_candidate_stride, misaligned, workspace_bytes, nullptr)
                                : sz_success_k;
    sz_status_t const status = backend.overlaps(engine, candidates, radius, shares, shares_query_stride,
                                                shares_candidate_stride, workspace.data(), workspace_bytes, nullptr);
    // A call refused for its other arguments is refused for them before its alignment.
    if (workspace_bytes && off != (status == sz_success_k ? sz_misaligned_k : status))
        fail_backend_(backend.name, "a workspace off the default alignment was not refused");
    return status;
}

/** Sketches @p texts through @p backend in a workspace of exactly the smallest bytes its sizing
 *  verb reports, after checking that a null, a one byte short and one 8 bytes off the default
 *  alignment are refused. */
inline sz_status_t ngrams_sketched_(ngrams_backend_t const &backend, sz_ngrams_engine_t const *engine,
                                    sz_strings_view_t const *texts, sz_size_t slots, sz_u8_t *sketches,
                                    sz_size_t sketches_stride) {
    sz_workspace_t needed {};
    if (backend.sketches_workspace(engine, texts->count, strings_bytes_(texts), slots, &needed, nullptr) !=
        sz_success_k)
        fail_backend_(backend.name, "the workspace of a well-formed batch could not be sized");
    if (needed.device.smallest_bytes > needed.device.fastest_bytes)
        fail_backend_(backend.name, "the smallest workspace exceeds the fastest");
    sz_size_t const workspace_bytes = needed.device.smallest_bytes;
    heap_vector<sz_byte_t> workspace = filled_vector(workspace_bytes + 8, {}, heap_allocator_<sz_byte_t>());
    sz_byte_t *const misaligned = workspace.data() + 8;
    if (workspace_bytes) {
        for (auto const &[pointer, bytes] : {std::pair<void *, sz_size_t> {workspace.data(), workspace_bytes - 1},
                                             std::pair<void *, sz_size_t> {nullptr, workspace_bytes}})
            if (backend.sketches(engine, texts, slots, sketches, sketches_stride, pointer, bytes, nullptr) !=
                sz_unexpected_dimensions_k)
                fail_backend_(backend.name, "a null or short workspace was not refused");
    }
    sz_status_t const off = workspace_bytes ? backend.sketches(engine, texts, slots, sketches, sketches_stride,
                                                               misaligned, workspace_bytes, nullptr)
                                            : sz_success_k;
    sz_status_t const status = backend.sketches(engine, texts, slots, sketches, sketches_stride, workspace.data(),
                                                workspace_bytes, nullptr);
    if (workspace_bytes && off != (status == sz_success_k ? sz_misaligned_k : status))
        fail_backend_(backend.name, "a workspace off the default alignment was not refused");
    return status;
}

/** The serial kernels, which every other backend is held to. */
inline constexpr ngrams_backend_t ngrams_serial_ {"serial",
                                                  sz_ngrams_engine_init_serial,
                                                  sz_ngrams_overlaps_workspace_serial,
                                                  sz_ngrams_overlaps_serial,
                                                  sz_ngrams_sketches_workspace_serial,
                                                  sz_ngrams_sketches_serial,
                                                  sz_ngrams_residues_serial,
                                                  sz_ngrams_sketch_serial};

/** The shares of every query, candidate and width @p backend scores within @p radius, into
 *  @p shares, one per triple, queries outermost and widths innermost. */
inline void ngrams_overlaps_tensor_(ngrams_backend_t const &backend, std::vector<std::string> const &queries,
                                    std::vector<std::string> const &candidates, std::vector<std::size_t> const &widths,
                                    sz_f32_t radius, std::span<sz_f32_t> shares) {
    handle_checked_heap_t heap;
    sz_strings_view_t const query_strings = strings_from_(queries);
    sz_strings_view_t const candidate_strings = strings_from_(candidates);
    sz_ngrams_engine_t engine {};
    if (backend.init(&engine, &query_strings, widths.data(), widths.size(), 0, &heap.allocator, nullptr) !=
        sz_success_k)
        fail_backend_(backend.name, "the engine refused a well-formed batch of queries");
    // An empty span may be null, which `memset` rejects.
    std::fill_n(shares.data(), shares.size(), std::numeric_limits<sz_f32_t>::quiet_NaN());
    if (ngrams_overlapped_(backend, &engine, &candidate_strings, radius, shares.data(),
                           candidates.size() * widths.size() * sizeof(sz_f32_t),
                           widths.size() * sizeof(sz_f32_t)) != sz_success_k)
        fail_backend_(backend.name, "the engine refused a well-formed batch of candidates");
    sz_ngrams_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** Runs @p queries against @p candidates through @p backend at @p widths into @p computed,
 *  asserting each share is the oracle's. */
inline void check_ngrams_oracle_(ngrams_backend_t const &backend, std::vector<std::string> const &queries,
                                 std::vector<std::string> const &candidates, std::vector<std::size_t> const &widths,
                                 std::vector<sz_f32_t> &computed) {
    computed.resize(queries.size() * candidates.size() * widths.size());
    // An empty tensor still reaches the engine as null, as the safety cases mean to check.
    ngrams_overlaps_tensor_(backend, queries, candidates, widths, 1.0f,
                            computed.empty() ? std::span<sz_f32_t> {} : std::span<sz_f32_t> {computed});
    std::size_t const candidate_stride = widths.size(), query_stride = candidates.size() * widths.size();
    for (std::size_t query = 0; query != queries.size(); ++query)
        for (std::size_t candidate = 0; candidate != candidates.size(); ++candidate)
            for (std::size_t width_index = 0; width_index != widths.size(); ++width_index)
                if (computed[query * query_stride + candidate * candidate_stride + width_index] !=
                    ngrams_reference_overlap_(queries[query], candidates[candidate], widths[width_index]))
                    fail_backend_(backend.name, "a share differs from the std::set oracle");
}

/** One backend's bounded rounds against @p exact, an unbounded tensor, scored into @p bounded: at
 *  each radius, a pair within it keeps every exact share, a pair 2⁻²⁴ or more past it shares zero
 *  at every width, and a pair between may do either. */
inline void check_ngrams_bounds_(ngrams_backend_t const &backend, std::vector<std::string> const &queries,
                                 std::vector<std::string> const &candidates, std::vector<std::size_t> const &widths,
                                 std::vector<sz_f32_t> const &exact, std::vector<sz_f32_t> &bounded) {
    std::vector<std::pair<sz_u64_t, sz_u64_t>> misses;
    for (std::size_t query = 0; query != queries.size(); ++query)
        for (std::size_t candidate = 0; candidate != candidates.size(); ++candidate) {
            sz_u64_t distinct = 0, found = 0;
            for (std::size_t width_index = 0; width_index != widths.size(); ++width_index) {
                std::set<std::uint32_t> const present = ngrams_reference_residues_(candidates[candidate],
                                                                                   widths[width_index]);
                for (std::uint32_t const residue : ngrams_reference_residues_(queries[query], widths[width_index]))
                    ++distinct, found += present.count(residue);
            }
            misses.emplace_back(distinct - found, distinct);
        }
    std::vector<sz_f32_t> shares;
    for (auto const [missed, distinct] : misses)
        shares.push_back(distinct ? (sz_f32_t)missed / (sz_f32_t)distinct : 0.0f);
    std::sort(shares.begin(), shares.end());
    bounded.resize(exact.size());
    for (sz_f32_t const radius :
         {0.0f, shares[shares.size() / 4], shares[shares.size() / 2], std::nextafter(shares.back(), 0.0f)}) {
        ngrams_overlaps_tensor_(backend, queries, candidates, widths, radius, bounded);
        for (std::size_t pair = 0; pair != misses.size(); ++pair) {
            auto const [missed, distinct] = misses[pair];
            bool const within = missed <= (double)radius * distinct;
            bool const past = missed >= ((double)radius + std::numeric_limits<sz_f32_t>::epsilon() / 2) * distinct;
            for (std::size_t width_index = 0; width_index != widths.size(); ++width_index) {
                std::size_t const slot = pair * widths.size() + width_index;
                bool const kept = bounded[slot] == exact[slot], dropped = bounded[slot] == 0.0f;
                if (within ? !kept : past ? !dropped : !kept && !dropped)
                    fail_backend_(backend.name, "a bounded share is neither the exact one nor zero past the radius");
            }
        }
    }
}

/**
 *  @brief One backend's overlaps against the @c std::set oracle and against serial, bit for bit.
 *
 *  One engine over every query must also match one engine per query, since batched and lone rows
 *  probe tables at different offsets.
 */
inline void check_ngrams_overlaps_(split_mix_generator_t &generator, ngrams_backend_t const &backend) {
    std::vector<std::size_t> const widths = {1, 3, 4, 6, 8, 11, 32};
    std::vector<sz_f32_t> computed, batched, lone, from_reference, from_candidate, bounded;
    for (std::size_t round = 0; round != scaled_iterations(8); ++round) {
        std::size_t const query_length = std::uniform_int_distribution<std::size_t>(0, 700)(generator);
        std::string query(query_length, '\0');
        randomize_string(generator, query);

        // Full bytes rarely repeat a window past width three, so half the candidates are cut from
        // the query itself and the rest come from a two-letter alphabet where every width repeats.
        std::vector<std::string> candidates;
        randomize_strings(generator, fuzzy_config_t("ab", 12, 0, 900), candidates);
        candidates.push_back(query);
        candidates.push_back(query.substr(query_length / 3));
        candidates.push_back(query + query);
        std::vector<std::string> const queries = {query, random_string(generator, query_length, "ab"), std::string()};
        check_ngrams_oracle_(backend, queries, candidates, widths, computed);

        std::size_t const query_stride = candidates.size() * widths.size();
        batched.resize(queries.size() * query_stride), lone.resize(query_stride);
        ngrams_overlaps_tensor_(backend, queries, candidates, widths, 1.0f, batched);
        for (std::size_t index = 0; index != queries.size(); ++index) {
            std::vector<std::string> const alone = {queries[index]};
            ngrams_overlaps_tensor_(backend, alone, candidates, widths, 1.0f, lone);
            if (std::memcmp(batched.data() + index * query_stride, lone.data(), query_stride * sizeof(sz_f32_t)) != 0)
                fail_backend_(backend.name, "a query's row differs between a batched engine and its own");
        }
    }

    std::vector<std::string> candidates;
    for (std::size_t round = 0; round != scaled_iterations(8); ++round) {
        std::string query(std::uniform_int_distribution<std::size_t>(0, 700)(generator), '\0');
        randomize_string(generator, query);
        randomize_strings(generator, fuzzy_config_t("ab", 12, 0, 900), candidates);
        candidates.push_back(query);
        candidates.push_back(query.substr(query.size() / 3));

        // The query, or a slice of it, planted in unrelated text holds every one of its N-grams.
        for (std::size_t planted = 0; planted != 4; ++planted) {
            std::size_t const first = planted ? std::uniform_int_distribution<std::size_t>(0, query.size())(generator)
                                              : 0;
            std::size_t const length =
                planted ? std::uniform_int_distribution<std::size_t>(0, query.size() - first)(generator) : query.size();
            std::string text(std::uniform_int_distribution<std::size_t>(0, 300)(generator), '\0');
            randomize_string(generator, text);
            text.insert(std::uniform_int_distribution<std::size_t>(0, text.size())(generator), query, first, length);
            candidates.push_back(text);
        }
        std::vector<std::string> const queries = {query, query.substr(query.size() / 2), std::string()};

        from_reference.resize(queries.size() * candidates.size() * widths.size());
        from_candidate.resize(from_reference.size());
        ngrams_overlaps_tensor_(ngrams_serial_, queries, candidates, widths, 1.0f, from_reference);
        ngrams_overlaps_tensor_(backend, queries, candidates, widths, 1.0f, from_candidate);
        if (std::memcmp(from_reference.data(), from_candidate.data(), from_reference.size() * sizeof(sz_f32_t)) != 0)
            fail_backend_(backend.name, "the engine's shares disagreed with serial");
        check_ngrams_bounds_(backend, queries, candidates, widths, from_reference, bounded);
    }
}

/** One backend's residues against the definition, at mixed widths with a zero among them, over
 *  lengths around every step a backend takes, from texts in blocks of exactly their bytes. */
inline void check_ngrams_residues_(split_mix_generator_t &generator, ngrams_backend_t const &backend) {
    std::vector<sz_size_t> const widths = {1, 3, 0, 2, 4, 5, 7, 8, 9, 16, 17, 31, 64, 200};
    for (std::size_t length = 0; length < 300; length += length < 80 ? 1 : 37) {
        std::unique_ptr<char[]> const exact(new char[length]);
        randomize_string(generator, {exact.get(), length});
        std::string_view const text {exact.get(), length};
        std::size_t const count = sz_ngrams_count(length, widths.data(), widths.size());
        std::vector<sz_f64_t> prefixes(length + 1, -1.0);
        std::vector<sz_u32_t> residues(count + 1, 0x55555555u);
        backend.residues(text.data(), length, widths.data(), widths.size(), prefixes.data(), residues.data());
        std::size_t written = 0;
        for (sz_size_t const width : widths)
            for (std::size_t first = 0; width && first + width <= length; ++first)
                if (residues[written++] != ngrams_reference_residue_(text.substr(first, width)))
                    fail_backend_(backend.name, "a residue differs from the definition");
        if (written != count || residues[count] != 0x55555555u)
            fail_backend_(backend.name, "the residues wrote other than their count");
    }
}

/** The sketches of @p texts, read from an accessor or a tape, through @p backend 's batch verb from
 *  an engine of no queries: @p slots bytes each, @p stride bytes apart, over a fill of 0x55. */
inline std::vector<sz_u8_t> ngrams_sketches_(ngrams_backend_t const &backend, std::vector<sz_size_t> const &widths,
                                             std::vector<std::string> const &texts, std::size_t slots,
                                             std::size_t stride, bool from_tape = false) {
    handle_checked_heap_t heap;
    std::string payload;
    std::vector<sz_u32_t> offsets;
    sz_strings_view_t const strings = from_tape ? strings_tape_from_(texts, payload, offsets) : strings_from_(texts);
    sz_ngrams_engine_t engine {};
    if (backend.init(&engine, nullptr, widths.data(), widths.size(), 0, &heap.allocator, nullptr) != sz_success_k)
        fail_backend_(backend.name, "an engine of no queries was refused");
    std::vector<sz_u8_t> sketches(texts.size() * stride, 0x55);
    if (ngrams_sketched_(backend, &engine, &strings, slots, sketches.data(), stride) != sz_success_k)
        fail_backend_(backend.name, "a well-formed batch of texts was refused");
    sz_ngrams_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
    return sketches;
}

/** One backend's sketches against the definition, at slot counts from one to past a device's pass,
 *  through the batch verb and the per-text kernel, at one width and at many, within the reach of a
 *  segment and past it, bit for bit, so every capability writes the same bytes. */
inline void check_ngrams_sketches_(split_mix_generator_t &generator, ngrams_backend_t const &backend) {
    std::vector<std::vector<sz_size_t>> const variants = {{5, 8}, {1}, {3, 70, 7, 2}, {300, 9, 192, 193}};
    for (std::vector<sz_size_t> const &widths : variants) {
        std::vector<std::string> texts(scaled_iterations(24));
        for (std::size_t index = 0; index != texts.size(); ++index) {
            std::size_t const longest = index % 8 ? 300 : 1500;
            std::size_t const length = std::uniform_int_distribution<std::size_t>(0, longest)(generator);
            if (index % 2) texts[index] = random_string(generator, length, "ab");
            else texts[index].resize(length), randomize_string(generator, texts[index]);
        }
        for (std::size_t const slots : {1u, 3u, 4u, 17u, 513u, 1024u}) {
            std::size_t const stride = slots + 3;
            std::vector<sz_u8_t> const batched = ngrams_sketches_(backend, widths, texts, slots, stride);
            if (batched != ngrams_sketches_(backend, widths, texts, slots, stride, true))
                fail_backend_(backend.name, "a tape's sketches differ from an accessor's");
            std::vector<sz_u32_t> ranks(slots);
            std::vector<sz_u8_t> whole(stride, 0x55);
            for (std::size_t index = 0; index != texts.size(); ++index) {
                std::string const &text = texts[index];
                std::vector<sz_u8_t> const expected = ngrams_reference_sketch_(widths, text, slots);
                sz_u8_t const *const row = batched.data() + index * stride;
                if (!std::equal(expected.begin(), expected.end(), row))
                    fail_backend_(backend.name, "a batch's sketch differs from the definition");
                if (row[slots] != 0x55 || row[slots + 1] != 0x55 || row[slots + 2] != 0x55)
                    fail_backend_(backend.name, "a batch wrote past a sketch's slots");
                if (!backend.sketch) continue;
                if (backend.sketch(text.data(), text.size(), widths.data(), widths.size(), ranks.data(), slots,
                                   whole.data()) != sz_success_k ||
                    !std::equal(expected.begin(), expected.end(), whole.begin()) || whole[slots] != 0x55)
                    fail_backend_(backend.name, "the per-text sketch differs from the definition");
            }
        }
    }
}

/** The share of all N-grams of @p first and @p second that both hold, and how many exist in all. */
inline std::pair<double, std::size_t> ngrams_reference_jaccard_(std::vector<sz_size_t> const &widths,
                                                                std::string_view first, std::string_view second) {
    std::set<std::string_view> first_ngrams, second_ngrams;
    for (sz_size_t const width : widths) {
        for (std::size_t start = 0; start + width <= first.size(); ++start)
            first_ngrams.insert(first.substr(start, width));
        for (std::size_t start = 0; start + width <= second.size(); ++start)
            second_ngrams.insert(second.substr(start, width));
    }
    std::size_t shared = 0;
    for (std::string_view const window : first_ngrams) shared += second_ngrams.count(window);
    std::size_t const united = first_ngrams.size() + second_ngrams.size() - shared;
    return {static_cast<double>(shared) / static_cast<double>(united), united};
}

/**
 *  @brief One backend's sketches against what they promise of shared N-grams.
 *
 *  Equal window sets give equal sketches whatever the order and the repeats, a width changes the
 *  sketch, and two texts agree at a slot with probability J + (1 - J) / 256 for their exact Jaccard
 *  index J. Over @c slots slots the share varies as J (1 - J) / slots, and a union of @c n N-grams
 *  under the slots spreads each window over a run of slots of random length, which adds about twice
 *  J (1 - J) / n. The summed drift of all pairs must sit within four standard deviations, and each
 *  pair whose union fills the slots within five, as a hundred such pairs a run meet a four-sigma
 *  stray about once in a hundred runs; a smaller union's share is a few exponential run lengths,
 *  whose tail no normal bound holds.
 */
inline void check_ngrams_jaccard_(split_mix_generator_t &generator, ngrams_backend_t const &backend) {
    std::size_t const slots = 512;

    // A text with no N-grams holds the low byte of all ones mixed at every slot.
    std::vector<sz_u8_t> const short_sketches = ngrams_sketches_(backend, {5, 8}, {"", "abcd"}, slots, slots);
    for (sz_u8_t const byte : short_sketches) expect_equal(byte, 0x4A);

    // Three texts of the same three N-grams, in other orders and counts, and one of a fourth.
    std::vector<sz_u8_t> const repeated = ngrams_sketches_(backend, {3}, {"abcabc", "bcabca", "cabcabcabcab", "abcabd"},
                                                           slots, slots);
    expect_true(std::equal(repeated.begin(), repeated.begin() + slots, repeated.begin() + slots));
    expect_true(std::equal(repeated.begin(), repeated.begin() + slots, repeated.begin() + 2 * slots));
    expect_true(!std::equal(repeated.begin(), repeated.begin() + slots, repeated.begin() + 3 * slots));

    // Equal bytes at two widths are two N-grams, so a width past the text leaves the sketch alone,
    // and a width within it changes it.
    std::vector<sz_u8_t> const narrow = ngrams_sketches_(backend, {4}, {"abcd"}, slots, slots);
    expect_true(narrow == ngrams_sketches_(backend, {4, 9}, {"abcd"}, slots, slots));
    expect_true(narrow != ngrams_sketches_(backend, {4, 3}, {"abcd"}, slots, slots));

    std::vector<sz_size_t> const widths = {5, 8};
    double drift = 0, drift_variance = 0;
    for (std::size_t const length : {16u, 100u, 450u, 2000u}) {
        std::size_t const pairs = 64;
        std::vector<std::string> texts;
        std::vector<std::pair<double, std::size_t>> shares;
        for (std::size_t pair = 0; pair != pairs; ++pair) {
            // The second text keeps a prefix of the first, a third of the pairs none of it.
            std::size_t const kept = pair % 3 ? std::uniform_int_distribution<std::size_t>(0, length)(generator) : 0;
            std::string const first = random_string(generator, length, "abcdefghijklm");
            std::string const second = first.substr(0, kept) + random_string(generator, length - kept, "nopqrstuvwxyz");
            shares.push_back(ngrams_reference_jaccard_(widths, first, second));
            texts.push_back(first), texts.push_back(second);
        }
        std::vector<sz_u8_t> const sketches = ngrams_sketches_(backend, widths, texts, slots, slots);
        for (std::size_t pair = 0; pair != pairs; ++pair) {
            auto const [share, united] = shares[pair];
            sz_u8_t const *const first = sketches.data() + 2 * pair * slots, *const second = first + slots;
            double agreements = 0;
            for (std::size_t slot = 0; slot != slots; ++slot) agreements += first[slot] == second[slot];
            double const expected = share + (1 - share) / 256;
            double const variance = expected * (1 - expected) * (1.0 / slots + 2.0 / static_cast<double>(united));
            // Under the slots, a pair's share is a sum of run lengths, too heavy-tailed to bound
            // one pair by.
            if (united >= slots && std::fabs(agreements / slots - expected) > 5 * std::sqrt(variance) + 1e-9)
                fail_backend_(backend.name, "a pair's agreeing slots stray from its Jaccard index");
            drift += agreements / slots - expected, drift_variance += variance;
        }
    }
    if (std::fabs(drift) > 4 * std::sqrt(drift_variance))
        fail_backend_(backend.name, "the agreeing slots are biased against the Jaccard index");
}

/** One backend on degenerate inputs: empties on either side, both, and none survive, as does a
 *  candidate narrower than the width or a width past the query; zero widths, a width of zero, a
 *  refused allocation, a stride under its own axis, no slots and too many widths are reported
 *  without touching the outputs; and known answers at three radii. */
inline void check_ngrams_safety_(ngrams_backend_t const &backend) {
    handle_checked_heap_t heap;
    sz_allocator_t refusing = refusing_c_allocator();
    std::vector<std::string> const words = {"sitting", "kitten"};
    std::vector<std::string> const kitten = {"kitten"};
    std::vector<std::string> const empty = {""};
    std::vector<std::string> const narrow = {"ab"};
    std::vector<std::string> const none;
    std::vector<std::size_t> const widths = {3, 8};
    std::vector<sz_f32_t> computed;

    check_ngrams_oracle_(backend, empty, words, widths, computed);
    check_ngrams_oracle_(backend, kitten, empty, widths, computed);
    check_ngrams_oracle_(backend, empty, empty, widths, computed);
    check_ngrams_oracle_(backend, kitten, none, widths, computed);
    check_ngrams_oracle_(backend, none, words, widths, computed);
    check_ngrams_oracle_(backend, kitten, narrow, widths, computed);

    ngrams_case_t const past_query = ngrams_past_query_case_();
    check_ngrams_oracle_(backend, past_query.queries, past_query.candidates, past_query.widths, computed);

    sz_strings_view_t const kitten_strings = strings_from_(kitten);
    sz_strings_view_t const words_strings = strings_from_(words);
    std::vector<std::size_t> const zero_width = {3, 0};
    sz_ngrams_engine_t engine {};
    if (backend.init(&engine, &kitten_strings, widths.data(), 0, 0, &heap.allocator, nullptr) !=
        sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "the engine accepted zero widths");
    if (backend.init(&engine, &kitten_strings, zero_width.data(), zero_width.size(), 0, &heap.allocator, nullptr) !=
        sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "the engine accepted a width of zero");
    if (sizeof(sz_size_t) > 4) {
        sz_size_t const oversized_width = (sz_size_t)0xFFFFFFFFu + 1u;
        if (backend.init(&engine, &kitten_strings, &oversized_width, 1, 0, &heap.allocator, nullptr) !=
            sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "the engine accepted a window width past 32 bits");
    }
    if (backend.init(&engine, &kitten_strings, widths.data(), widths.size(), 0, &refusing, nullptr) != sz_bad_alloc_k)
        fail_backend_(backend.name, "the engine did not report the refused allocation");
    if (backend.init(&engine, &kitten_strings, widths.data(), widths.size(), 0, &heap.allocator, nullptr) !=
        sz_success_k)
        fail_backend_(backend.name, "the engine refused a well-formed batch of queries");

    sz_workspace_t needed {};
    expect_equal(backend.overlaps_workspace(&engine, STRINGZILLA_SIZE_MAX / 3 + 1, 0, &needed, nullptr),
                 sz_unexpected_dimensions_k);
    expect_equal(backend.overlaps_workspace(&engine, 1, STRINGZILLA_SIZE_MAX, &needed, nullptr),
                 sz_unexpected_dimensions_k);

    sz_f32_t const unwritten = std::numeric_limits<sz_f32_t>::quiet_NaN();
    sz_size_t const candidate_stride = widths.size() * sizeof(sz_f32_t);
    sz_size_t const query_stride = words.size() * candidate_stride;
    sz_f32_t refused[4] = {unwritten, unwritten, unwritten, unwritten};
    std::vector<std::string> const repeated(2 * sizeof(sz_f32_t), "kitten");
    sz_strings_view_t const repeated_strings = strings_from_(repeated);
    expect_equal(ngrams_overlapped_(backend, &engine, &repeated_strings, 1.0f, refused, query_stride,
                                    STRINGZILLA_SIZE_MAX / 2 + 1),
                 sz_unexpected_dimensions_k);
    if (ngrams_overlapped_(backend, &engine, &words_strings, 1.0f, refused, query_stride,
                           candidate_stride - sizeof(sz_f32_t)) != sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "the engine accepted a candidate stride under its widths");
    if (ngrams_overlapped_(backend, &engine, &words_strings, 1.0f, refused, query_stride - sizeof(sz_f32_t),
                           candidate_stride) != sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "the engine accepted a query stride under its candidates");

    // "sitting" holds one of the four distinct N-grams of "kitten" at width three, "itt", so it
    // misses three of four, and "kitten" misses none of its four; no text holds a window of eight.
    sz_f32_t const three_quarters = 0.75f;
    sz_f32_t bounded[4] = {unwritten, unwritten, unwritten, unwritten};
    expect_equal(ngrams_overlapped_(backend, &engine, &words_strings, 0.0f, bounded, query_stride, candidate_stride),
                 sz_success_k);
    if (bounded[0] != 0.0f || bounded[1] != 0.0f || bounded[2] != 1.0f || bounded[3] != 0.0f)
        fail_backend_(backend.name, "a zero radius kept a pair past it or dropped an identical one");
    expect_equal(ngrams_overlapped_(backend, &engine, &words_strings, std::nextafter(three_quarters, 0.0f), bounded,
                                    query_stride, candidate_stride),
                 sz_success_k);
    if (bounded[0] != 0.0f || bounded[1] != 0.0f || bounded[2] != 1.0f || bounded[3] != 0.0f)
        fail_backend_(backend.name, "a radius just short of three quarters kept a pair missing three of four");
    expect_equal(
        ngrams_overlapped_(backend, &engine, &words_strings, three_quarters, bounded, query_stride, candidate_stride),
        sz_success_k);
    if (bounded[0] != 0.25f || bounded[1] != 0.0f || bounded[2] != 1.0f || bounded[3] != 0.0f)
        fail_backend_(backend.name, "a radius of three quarters dropped a pair missing three of four");
    for (sz_f32_t const &untouched : refused)
        if (std::memcmp(&untouched, &unwritten, sizeof(unwritten)) != 0)
            fail_backend_(backend.name, "a refused call still wrote a share");

    // The same engine sketches, refusing zero slots and a stride under them, and writes nothing for
    // an empty batch.
    std::size_t const slots = 64;
    std::vector<sz_u8_t> untouched(words.size() * slots, 0x55);
    sz_strings_view_t const none_strings = strings_from_(none);
    if (ngrams_sketched_(backend, &engine, &none_strings, slots, untouched.data(), slots) != sz_success_k)
        fail_backend_(backend.name, "an empty batch was refused");
    if (ngrams_sketched_(backend, &engine, &words_strings, 0, untouched.data(), slots) != sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "a sketch of no slots was accepted");
    if (ngrams_sketched_(backend, &engine, &words_strings, slots, untouched.data(), slots - 1) !=
        sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "a stride under the slots was accepted");
    sz_ngrams_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);

    if (backend.sketch) {
        std::vector<sz_size_t> const zero = {3, 0}, many(sz_ngrams_widths_max_k + 1, 3), short_widths = {5, 8, 64};
        std::vector<sz_u32_t> ranks(slots);
        if (backend.sketch("sitting", 7, zero.data(), zero.size(), ranks.data(), slots, untouched.data()) !=
            sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "the per-text sketch accepted a width of zero");
        if (backend.sketch("sitting", 7, many.data(), many.size(), ranks.data(), slots, untouched.data()) !=
            sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "the per-text sketch accepted more widths than the bound");
        if (backend.sketch("sitting", 7, short_widths.data(), short_widths.size(), ranks.data(), 0, untouched.data()) !=
            sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "the per-text sketch accepted a sketch of no slots");
        std::vector<sz_u8_t> whole(slots);
        if (backend.sketch("", 0, nullptr, 0, ranks.data(), slots, whole.data()) != sz_success_k ||
            std::count(whole.begin(), whole.end(), 0x4A) != (std::ptrdiff_t)slots)
            fail_backend_(backend.name, "a sketch of no widths was not all 0x4A");
    }
    for (sz_u8_t const byte : untouched)
        if (byte != 0x55) fail_backend_(backend.name, "an empty batch or a refused call wrote a sketch");
}

#pragma endregion Ngrams

#pragma region Substrings

/** One match as the oracle and the backends both spell it, so a differential is one comparison. */
struct substrings_case_t {
    std::size_t haystack_index;
    std::size_t needle_index;
    std::size_t byte_offset;
    std::size_t byte_length;

    bool operator==(substrings_case_t const &other) const noexcept {
        return haystack_index == other.haystack_index && needle_index == other.needle_index &&
               byte_offset == other.byte_offset && byte_length == other.byte_length;
    }
    bool operator<(substrings_case_t const &other) const noexcept {
        if (haystack_index != other.haystack_index) return haystack_index < other.haystack_index;
        if (byte_offset != other.byte_offset) return byte_offset < other.byte_offset;
        if (byte_length != other.byte_length) return byte_length < other.byte_length;
        return needle_index < other.needle_index;
    }
};

/** Every match a call should report, in order. */
using expected_matches_t = std::vector<substrings_case_t>;

/** One tier's engine builder and the verbs it then answers, so every compiled tier meets the
 *  oracle, not only the dispatched one. */
struct substrings_tier_t {
    sz_kernel_substrings_engine_init_t init;
    sz_kernel_substrings_counts_t counts;
    sz_kernel_substrings_search_t search;
    sz_kernel_substrings_replace_t replace;
    sz_kernel_substrings_bm25_scores_t bm25_scores;
    sz_kernel_substrings_workspace_t workspace;
};

/** The serial builder and verbs, which every other tier is held to. */
inline constexpr substrings_tier_t substrings_serial {
    .init = sz_substrings_engine_init_serial,
    .counts = sz_substrings_counts_serial,
    .search = sz_substrings_search_serial,
    .replace = sz_substrings_replace_serial,
    .bm25_scores = sz_substrings_bm25_scores_serial,
    .workspace = sz_substrings_workspace_serial,
};

/** The smallest host workspace @p sizing reports for @p engine, on the default alignment every verb
 *  checks, and the overflow word the emitting verbs write beside it. */
struct substrings_workspace_t {
    heap_vector<sz_byte_t> block {heap_allocator_<sz_byte_t>()};
    sz_size_t overflow = STRINGZILLA_SIZE_MAX;

    substrings_workspace_t(sz_kernel_substrings_workspace_t sizing, sz_substrings_engine_t const &engine,
                           sz_size_t haystacks_count) {
        sz_workspace_t needed {};
        expect_equal(sizing(&engine, haystacks_count, 0, &needed, nullptr), sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        expect_equal(block.resize_uninitialized(needed.device.smallest_bytes), status_t::success_k);
    }
    void *data() noexcept { return block.data(); }
    sz_size_t bytes() const noexcept { return block.size(); }
};

/** Binds a collection over a vector of strings through @p views, as every verb here takes one. */
inline sz_strings_view_t strings_over_(std::vector<std::string> const &texts, std::vector<sz_string_view_t> &views) {
    views.resize(texts.size());
    for (std::size_t index = 0; index != texts.size(); ++index)
        views[index].start = texts[index].data(), views[index].length = texts[index].size();
    sz_strings_view_t strings;
    sz_strings_from_string_views(views.data(), views.size(), &strings);
    return strings;
}

/** Folds @p text with the serial folder, which is the stream an uncased automaton walks. */
inline std::string folded_(std::string const &text) {
    std::string folded(text.size() * 4 + 4, '\0');
    std::size_t const written = kernel_result<sz_size_t>(sz_utf8_uncased_fold_serial, text.data(), text.size(),
                                                         &folded[0]);
    folded.resize(written);
    return folded;
}

/**
 *  @brief Where the source codepoint behind each folded byte starts and ends.
 *
 *  A folded match snaps outward onto whole codepoints, so a folded span `[first, last)` becomes the
 *  source span `[starts[first], ends[last - 1])`. Snapping the end onto the producing codepoint's
 *  own start instead would collapse a match ending inside an expansion to nothing.
 */
struct folded_origins_t {

    /** Source offset the codepoint behind each folded byte begins at. */
    std::vector<std::size_t> starts;

    /** Source offset just past that codepoint. */
    std::vector<std::size_t> ends;
};

inline folded_origins_t folded_origins_(std::string const &text) {
    folded_origins_t origins;
    std::size_t offset = 0;
    while (offset < text.size()) {
        sz_rune_t rune;
        sz_rune_length_t const consumed = sz_rune_decode(text.data() + offset, text.data() + text.size(), &rune);
        std::size_t const source_length = consumed == sz_rune_invalid_k ? 1 : (std::size_t)consumed;
        std::string const image = folded_(text.substr(offset, source_length));
        for (std::size_t byte = 0; byte != image.size(); ++byte)
            origins.starts.push_back(offset), origins.ends.push_back(offset + source_length);
        offset += source_length;
    }
    return origins;
}

/** Every match of every needle at every offset, which is what the automaton must agree with. */
inline std::vector<substrings_case_t> oracle_overlapping_(std::vector<std::string> const &haystacks,
                                                          std::vector<std::string> const &needles,
                                                          sz_case_sensitivity_t sensitivity) {
    std::vector<substrings_case_t> found;
    for (std::size_t haystack_index = 0; haystack_index != haystacks.size(); ++haystack_index) {
        std::string const &haystack = haystacks[haystack_index];
        if (sensitivity == sz_cased_k) {
            for (std::size_t needle_index = 0; needle_index != needles.size(); ++needle_index) {
                std::string const &needle = needles[needle_index];
                if (needle.empty() || needle.size() > haystack.size()) continue;
                for (std::size_t offset = 0; offset + needle.size() <= haystack.size(); ++offset)
                    if (std::memcmp(haystack.data() + offset, needle.data(), needle.size()) == 0)
                        found.push_back({haystack_index, needle_index, offset, needle.size()});
            }
            continue;
        }

        // The automaton walks folded bytes, so the oracle does too, and reports the source span the
        // folded one snaps outward onto. Distinct folded offsets can snap onto one source span,
        // which is the repeat the walk collapses, so the oracle collapses it here as well.
        std::string const folded_haystack = folded_(haystack);
        folded_origins_t const origins = folded_origins_(haystack);
        expect_equal(origins.starts.size(), folded_haystack.size());
        for (std::size_t needle_index = 0; needle_index != needles.size(); ++needle_index) {
            std::string const folded_needle = folded_(needles[needle_index]);
            if (folded_needle.empty() || folded_needle.size() > folded_haystack.size()) continue;
            std::size_t previous_offset = haystack.size() + 1, previous_length = 0;
            for (std::size_t offset = 0; offset + folded_needle.size() <= folded_haystack.size(); ++offset) {
                if (std::memcmp(folded_haystack.data() + offset, folded_needle.data(), folded_needle.size()) != 0)
                    continue;
                std::size_t const source_offset = origins.starts[offset];
                std::size_t const source_end = origins.ends[offset + folded_needle.size() - 1];
                if (source_offset == previous_offset && source_end - source_offset == previous_length) continue;
                previous_offset = source_offset, previous_length = source_end - source_offset;
                found.push_back({haystack_index, needle_index, source_offset, previous_length});
            }
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

/** The greedy cover the leftmost policies name, taken over the oracle's own overlapping matches. */
inline std::vector<substrings_case_t> oracle_leftmost_(std::vector<substrings_case_t> const &overlapping,
                                                       std::size_t haystacks_count,
                                                       sz_substrings_overlap_policy_t policy) {
    std::vector<substrings_case_t> kept;
    for (std::size_t haystack_index = 0; haystack_index != haystacks_count; ++haystack_index) {
        std::size_t cursor = 0;
        for (;;) {
            substrings_case_t const *chosen = nullptr;
            for (substrings_case_t const &candidate : overlapping) {
                if (candidate.haystack_index != haystack_index || candidate.byte_offset < cursor) continue;
                if (!chosen) {
                    chosen = &candidate;
                    continue;
                }
                if (candidate.byte_offset != chosen->byte_offset) {
                    if (candidate.byte_offset < chosen->byte_offset) chosen = &candidate;
                    continue;
                }
                if (policy == sz_substrings_leftmost_longest_k && candidate.byte_length != chosen->byte_length) {
                    if (candidate.byte_length > chosen->byte_length) chosen = &candidate;
                    continue;
                }
                if (candidate.needle_index < chosen->needle_index) chosen = &candidate;
            }
            if (!chosen) break;
            kept.push_back(*chosen);
            cursor = chosen->byte_offset + chosen->byte_length;
        }
    }
    std::sort(kept.begin(), kept.end());
    return kept;
}

/** The rewrite that cover implies, spliced by the oracle rather than by the backend. */
inline std::string oracle_rewrite_(std::string const &haystack, std::size_t haystack_index,
                                   std::vector<substrings_case_t> const &cover,
                                   std::vector<std::string> const &replacements) {
    std::string rewritten;
    std::size_t cursor = 0;
    for (substrings_case_t const &match : cover) {
        if (match.haystack_index != haystack_index) continue;
        rewritten.append(haystack, cursor, match.byte_offset - cursor);
        rewritten.append(replacements[match.needle_index]);
        cursor = match.byte_offset + match.byte_length;
    }
    rewritten.append(haystack, cursor, haystack.size() - cursor);
    return rewritten;
}

/** The relative tolerance BM25 scores meet against @c oracle_bm25_ and across devices. */
inline constexpr double bm25_tolerance_k = 1e-5;

/** BM25 over the oracle's own overlapping matches, summed in double precision in any order into
 *  @p scores, one per haystack. */
inline void oracle_bm25_(std::vector<substrings_case_t> const &overlapping, std::vector<std::string> const &haystacks,
                         std::size_t needles_count, std::vector<sz_f32_t> const &document_lengths,
                         sz_substrings_bm25_t const &parameters, std::vector<sz_f32_t> const &weights,
                         std::span<sz_f64_t> scores) {
    std::vector<std::vector<std::size_t>> frequencies(haystacks.size(), std::vector<std::size_t>(needles_count));
    for (substrings_case_t const &match : overlapping) ++frequencies[match.haystack_index][match.needle_index];
    std::fill_n(scores.data(), scores.size(), (sz_f64_t)0);
    for (std::size_t haystack_index = 0; haystack_index != haystacks.size(); ++haystack_index) {
        double const length = document_lengths.empty() ? (double)haystacks[haystack_index].size()
                                                       : (double)document_lengths[haystack_index];
        double const normalization = parameters.length_normalization;
        double const saturation = parameters.term_frequency_saturation;
        double const norm = normalization > 0
                                ? 1 - normalization + normalization * length / parameters.average_document_length
                                : 1;
        for (std::size_t needle_index = 0; needle_index != needles_count; ++needle_index) {
            double const frequency = (double)frequencies[haystack_index][needle_index];
            if (frequency)
                scores[haystack_index] += weights[needle_index] * frequency * (saturation + 1) /
                                          (frequency + saturation * norm);
        }
    }
}

/** One tier's BM25 against the oracle, by byte lengths and by caller-given ones, with and without
 *  length normalization. */
inline void check_bm25_(substrings_tier_t const &tier, sz_substrings_engine_t *engine,
                        sz_strings_view_t const *haystack_strings, std::vector<std::string> const &haystacks,
                        std::vector<substrings_case_t> const &overlapping, substrings_workspace_t &workspace) {
    std::size_t const needles_count = engine->needles_count;
    std::vector<sz_f32_t> weights(needles_count), given_lengths(haystacks.size());
    for (std::size_t index = 0; index != needles_count; ++index) weights[index] = 0.5f + (float)(index % 7) * 0.25f;
    double bytes_total = 0, given_total = 0;
    for (std::size_t index = 0; index != haystacks.size(); ++index) {
        given_lengths[index] = (sz_f32_t)(1 + index % 5);
        bytes_total += haystacks[index].size(), given_total += given_lengths[index];
    }

    std::vector<sz_f64_t> expected(haystacks.size());
    for (std::vector<sz_f32_t> const &lengths : {std::vector<sz_f32_t>(), given_lengths}) {
        double const average = (lengths.empty() ? bytes_total : given_total) / haystacks.size();
        sz_substrings_bm25_t const normalized {1.2f, 0.75f, (sz_f32_t)(average > 0 ? average : 1)};
        sz_substrings_bm25_t const unnormalized {1.2f, 0.0f, 0.0f};
        for (sz_substrings_bm25_t const &parameters : {normalized, unnormalized}) {
            oracle_bm25_(overlapping, haystacks, needles_count, lengths, parameters, weights, expected);
            std::vector<sz_f32_t> scores(haystacks.size(), -1);
            expect_equal(tier.bm25_scores(engine, haystack_strings, lengths.empty() ? nullptr : lengths.data(),
                                          &parameters, weights.data(), scores.data(), sizeof(sz_f32_t),
                                          workspace.data(), workspace.bytes(), nullptr),
                         sz_success_k);
            for (std::size_t index = 0; index != haystacks.size(); ++index)
                expect_near(scores[index], expected[index], bm25_tolerance_k);
        }
    }
}

/** Reads every match the engine reports, sized by the last boundary a call of no capacity leaves,
 *  then checks that a capacity between none and the total writes the leading ones. */
inline std::vector<substrings_case_t> backend_find_(substrings_tier_t const &tier, sz_substrings_engine_t *engine,
                                                    sz_strings_view_t const *haystacks,
                                                    substrings_workspace_t &workspace) {
    std::vector<sz_size_t> offsets(haystacks->count + 1, 0);
    expect_equal(tier.search(engine, haystacks, nullptr, 0, offsets.data(), &workspace.overflow, workspace.data(),
                             workspace.bytes(), nullptr),
                 sz_success_k);
    sz_size_t const total = offsets[haystacks->count];
    expect_equal(workspace.overflow, 0);

    std::vector<sz_match_t> matches(total);
    expect_equal(tier.search(engine, haystacks, matches.data(), matches.size(), offsets.data(), &workspace.overflow,
                             workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_true(offsets[haystacks->count] == total && workspace.overflow == 0);

    if (total > 1) {
        sz_match_t const sentinel {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX,
                                   STRINGZILLA_SIZE_MAX};
        std::vector<sz_match_t> leading(total, sentinel);
        sz_size_t const partial = total / 2;
        expect_equal(tier.search(engine, haystacks, leading.data(), partial, offsets.data(), &workspace.overflow,
                                 workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        expect_equal(offsets[haystacks->count], total, "A partial capacity still names the whole total");
        for (std::size_t index = 0; index != total; ++index)
            expect_true(
                std::memcmp(&leading[index], index < partial ? &matches[index] : &sentinel, sizeof(sz_match_t)) == 0,
                "A partial capacity writes exactly the leading matches");
    }

    std::vector<substrings_case_t> reported(total);
    for (std::size_t index = 0; index != total; ++index)
        reported[index] = {matches[index].haystack_index, matches[index].needle_index, matches[index].byte_offset,
                           matches[index].byte_length};
    std::sort(reported.begin(), reported.end());
    return reported;
}

/** One vocabulary against one corpus under one policy, built and walked by @p tier, and compared
 *  with the oracle on every verb. */
inline void check_corpus_(substrings_tier_t const &tier, std::vector<std::string> const &haystacks,
                          std::vector<std::string> const &needles, sz_case_sensitivity_t sensitivity,
                          sz_substrings_overlap_policy_t policy,
                          std::size_t hot_states = STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO) {
    handle_checked_heap_t heap;
    std::vector<sz_string_view_t> haystack_views, needle_views, replacement_views;
    sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
    sz_strings_view_t const needle_strings = strings_over_(needles, needle_views);

    sz_substrings_engine_t engine;
    expect_equal(tier.init(&engine, &needle_strings, sensitivity, policy, hot_states, 0, 0, &heap.allocator, nullptr),
                 sz_success_k);
    expect_equal(engine.needles_count, needles.size());
    substrings_workspace_t workspace(tier.workspace, engine, haystacks.size());

    std::vector<substrings_case_t> const overlapping = oracle_overlapping_(haystacks, needles, sensitivity);
    std::vector<substrings_case_t> const expected = policy == sz_substrings_overlapping_k
                                                        ? overlapping
                                                        : oracle_leftmost_(overlapping, haystacks.size(), policy);

    // Every match, located the same way the oracle locates it.
    std::vector<substrings_case_t> const reported = backend_find_(tier, &engine, &haystack_strings, workspace);
    if (expect_equal(reported.size(), expected.size()))
        for (std::size_t index = 0; index != reported.size(); ++index) expect_equal(reported[index], expected[index]);

    // The per-haystack counts, which a separate walk answers and so can disagree with the matches.
    std::vector<sz_size_t> counts(haystacks.size(), 0);
    expect_equal(tier.counts(&engine, &haystack_strings, counts.data(), sizeof(sz_size_t), &workspace.overflow,
                             workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    for (std::size_t haystack_index = 0; haystack_index != haystacks.size(); ++haystack_index) {
        std::size_t owned = 0;
        for (substrings_case_t const &match : expected) owned += match.haystack_index == haystack_index;
        expect_equal(counts[haystack_index], owned);
    }

    // BM25 reads raw overlapping frequencies, so it is checked once per corpus, not per policy.
    if (policy == sz_substrings_overlapping_k)
        check_bm25_(tier, &engine, &haystack_strings, haystacks, overlapping, workspace);

    // The rewrite, which only a cover admits.
    if (policy != sz_substrings_overlapping_k) {
        std::vector<std::string> replacements;
        for (std::size_t needle_index = 0; needle_index != needles.size(); ++needle_index)
            replacements.push_back(needle_index % 3 == 0 ? std::string() : "<" + std::to_string(needle_index) + ">");
        sz_strings_view_t const replacement_strings = strings_over_(replacements, replacement_views);

        std::vector<sz_size_t> offsets(haystacks.size() + 1, 0);
        expect_equal(tier.replace(&engine, &haystack_strings, &replacement_strings, nullptr, 0, offsets.data(),
                                  &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        expect_equal(workspace.overflow, 0);

        std::vector<char> tape(offsets[haystacks.size()]);
        expect_equal(tier.replace(&engine, &haystack_strings, &replacement_strings,
                                  tape.empty() ? nullptr : tape.data(), tape.size(), offsets.data(),
                                  &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        std::string whole;
        for (std::size_t haystack_index = 0; haystack_index != haystacks.size(); ++haystack_index) {
            std::string const rewritten = oracle_rewrite_(haystacks[haystack_index], haystack_index, expected,
                                                          replacements);
            std::size_t const first = offsets[haystack_index], last = offsets[haystack_index + 1];
            expect_equal(last - first, rewritten.size());
            expect_true(rewritten.empty() || std::memcmp(tape.data() + first, rewritten.data(), rewritten.size()) == 0);
            whole += rewritten;
        }

        // A target shorter than the rewrite receives its leading bytes and nothing past them.
        if (whole.size() > 1) {
            std::size_t const capacity = whole.size() / 2 + 1;
            std::vector<char> leading(whole.size(), '\x7F');
            expect_equal(
                tier.replace(&engine, &haystack_strings, &replacement_strings, leading.data(), capacity, offsets.data(),
                             &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                sz_success_k);
            expect_equal(offsets[haystacks.size()], whole.size());
            expect_true(std::memcmp(leading.data(), whole.data(), capacity) == 0 &&
                            std::all_of(leading.begin() + capacity, leading.end(), [](char c) { return c == '\x7F'; }),
                        "A short target holds exactly the rewrite's leading bytes");
        }
    }

    sz_substrings_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** The same corpus under every policy, so one call covers a vocabulary's whole behaviour. */
inline void check_policies_(substrings_tier_t const &tier, std::vector<std::string> const &haystacks,
                            std::vector<std::string> const &needles, sz_case_sensitivity_t sensitivity,
                            std::size_t hot_states = STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO) {
    check_corpus_(tier, haystacks, needles, sensitivity, sz_substrings_overlapping_k, hot_states);
    check_corpus_(tier, haystacks, needles, sensitivity, sz_substrings_leftmost_longest_k, hot_states);
    check_corpus_(tier, haystacks, needles, sensitivity, sz_substrings_leftmost_first_k, hot_states);
}

/**
 *  @brief The same corpus at every tier split, the only way the cold tier is reached at all.
 *
 *  A default build keeps thousands of states hot, so every vocabulary small enough to compare
 *  against a brute-force oracle is entirely hot and the double array is never read. Sweeping the
 *  split walks the same answers through the dense rows, a mixed automaton, and an all-cold one.
 */
inline void check_tier_splits_(substrings_tier_t const &tier, std::vector<std::string> const &haystacks,
                               std::vector<std::string> const &needles, sz_case_sensitivity_t sensitivity) {
    for (std::size_t hot_states : {(std::size_t)0, (std::size_t)1, (std::size_t)2, (std::size_t)4, (std::size_t)8,
                                   (std::size_t)32, STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO})
        check_policies_(tier, haystacks, needles, sensitivity, hot_states);
}

/** The textbook cases, where a wrong failure link or a missed output run shows up by name. */
inline void check_substrings_unit_(substrings_tier_t const &tier) {
    // The canonical Aho-Corasick vocabulary: nested suffixes, so every state inherits a run.
    check_policies_(tier, {"ushers"}, {"he", "she", "his", "hers"}, sz_cased_k);

    // A needle that is a suffix of another, over text that spells both at once.
    check_policies_(tier, {"abcd", "abcde", "zzz"}, {"bc", "abcd", "cd", "d"}, sz_cased_k);

    // One needle repeated, which is what exercises the leftmost cursor rather than the ranking.
    check_policies_(tier, {"aaaaaaaa"}, {"aa", "aaa"}, sz_cased_k);

    // A vocabulary no haystack hits, so the cover drains nothing and the ring stays zero.
    check_policies_(tier, {"the quick brown fox", ""}, {"zebra", "quetzal"}, sz_cased_k);

    // Bytes outside ASCII, byte-exact, with a lead byte a folded walk would have resynchronized on.
    check_policies_(tier, {std::string("\xC3\xA9\xE2\x82\xAC\xFF\xFE", 7)}, {std::string("\xFF\xFE", 2), "\xC3\xA9"},
                    sz_cased_k);

    // Case folding, where the needle and the haystack agree only after both are folded.
    check_policies_(tier, {"Hello World", "HELLO", "hello"}, {"hello", "WORLD"}, sz_uncased_k);

    // The sharp S folds to two runes, so one source codepoint spans two folded bytes and a match
    // can end at either of them - the repeat the walk collapses.
    check_policies_(tier, {"Straße", "STRASSE", "strasse"}, {"strasse", "sse", "s"}, sz_uncased_k);

    // The Kelvin sign folds to one ASCII byte, contracting three source bytes into one folded one.
    check_policies_(tier, {"\xE2\x84\xAA elvin", "kelvin"}, {"k", "kelvin"}, sz_uncased_k);

    // Malformed UTF-8 in the haystack, which an uncased walk resynchronizes past byte by byte.
    check_policies_(tier,
                    {std::string("ab\xFF" "cd", 5), // "\xFFc" is one escape
                     "abcd"},
                    {"ab", "cd"}, sz_uncased_k);

    // A chain trie split one state into the hot tier, walked over a byte no needle spells. A cold
    // state's own slot sits inside its children's addressing window, so a slot recorded as its own
    // owner answers that state's probe as an edge, and the walk stays deep where it should have
    // fallen to the root.
    check_tier_splits_(tier,
                       {std::string("aaaa\x01" "aaaa", 9), // "\x01a" is one escape
                        "aaaaaaaa"},
                       {"a", "aa", "aaa", "aaaa"}, sz_cased_k);

    // Every tier split over the canonical vocabulary: a cold state's probe can land on a slot a hot
    // state's child owns, so a mixed automaton is its own case, not a shade of the two extremes.
    check_tier_splits_(tier, {"ushers", "she sells seashells"}, {"he", "she", "his", "hers"}, sz_cased_k);
    check_tier_splits_(tier, {"abcabcabc", "aaaa"}, {"a", "ab", "abc", "bc", "c"}, sz_cased_k);
    check_tier_splits_(tier, {"Straße", "STRASSE"}, {"strasse", "sse", "s"}, sz_uncased_k);

    // Uppercase needles in a byte-exact vocabulary, which the folded vocabularies' column aliasing
    // must not touch.
    check_policies_(tier, {"AbabAB aBAb", "ABAB"}, {"Ab", "ab", "AB", "bA"}, sz_cased_k);

    // A single-byte vocabulary, whose leftmost ring is narrower than one bitmap word.
    check_policies_(tier, {"aabbaab", "b"}, {"a", "b"}, sz_cased_k);

    // A folded needle past 21 bytes: its source span triples, and its ring spans several words.
    check_policies_(tier, {"The Quick Brown Fox Jumps Over The Lazy Dog, the quick brown fox jumps over the lazy dog"},
                    {"quick brown fox jumps over", "the lazy dog", "fox"}, sz_uncased_k);

    // An all-cold automaton, so every step probes the double array and chases failure links.
    handle_checked_heap_t heap;
    std::vector<std::string> const needles {"he", "she", "his", "hers"};
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const needle_strings = strings_over_(needles, views);
    sz_substrings_engine_t engine;
    expect_equal(
        tier.init(&engine, &needle_strings, sz_cased_k, sz_substrings_overlapping_k, 0, 0, 0, &heap.allocator, nullptr),
        sz_success_k);
    expect_equal(engine.hot_count, 0);
    sz_substrings_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** Random vocabularies over random corpora, which reach the packing search's fallbacks. */
inline void check_substrings_equivalence_(split_mix_generator_t &generator, substrings_tier_t const &tier) {
    char const *const alphabets[] = {"ab", "abcdefgh", "abcdefghijklmnopqrstuvwxyz"};
    std::size_t const rounds = scaled_iterations(24);

    for (std::size_t round = 0; round != rounds; ++round) {
        char const *const alphabet = alphabets[round % 3];
        std::size_t const needles_count = 1 + (round * 7) % 24;
        std::size_t const haystacks_count = 1 + (round * 5) % 9;

        std::vector<std::string> needles;
        for (std::size_t index = 0; index != needles_count; ++index)
            needles.push_back(random_string(generator, 1 + (index * 3 + round) % 7, alphabet));
        // A vocabulary may not repeat a needle under folding either, and a duplicate would make two
        // needle indices report the same span, which the oracle's own order could not tell apart.
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());

        std::vector<std::string> haystacks;
        for (std::size_t index = 0; index != haystacks_count; ++index)
            haystacks.push_back(random_string(generator, (index * 11 + round * 3) % 200, alphabet));

        check_policies_(tier, haystacks, needles, sz_cased_k);
        check_policies_(tier, haystacks, needles, sz_uncased_k);
    }

    // Haystacks spanning several ordered rounds, so leftmost covers stitch windows and rounds
    // together, and folded vocabularies meet single-byte and multi-byte text alike.
    for (std::size_t round = 0; round != scaled_iterations(6); ++round) {
        char const *const alphabet = alphabets[round % 3];
        std::vector<std::string> needles, haystacks;
        for (std::size_t index = 0; index != 1 + (round * 5) % 17; ++index)
            needles.push_back(random_string(generator, 1 + (index + round) % 9, alphabet));
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
        for (std::size_t index = 0; index != 3; ++index)
            haystacks.push_back(random_string(generator, 2048 * (1 + index) + round * 131, alphabet));
        std::string mixed = haystacks.back();
        mixed.insert(mixed.size() / 3, "Straße ÄÖÜ \xE2\x84\xAA");
        haystacks.push_back(mixed);
        std::string uppercased = haystacks.front();
        for (char &character : uppercased) character = (char)std::toupper((unsigned char)character);
        haystacks.push_back(uppercased);
        check_policies_(tier, haystacks, needles, sz_cased_k);
        check_policies_(tier, haystacks, needles, sz_uncased_k);
    }

    // Needles opening on letters the text rarely holds, so fewer than one byte in eight leaves the
    // root and the tiers skip between live bytes rather than stepping every one.
    for (std::size_t round = 0; round != scaled_iterations(4); ++round) {
        std::vector<std::string> const needles {"zebra", "quartz", "qu", "zz", "quiz", "z"};
        std::vector<std::string> haystacks;
        for (std::size_t index = 0; index != 4; ++index) {
            std::string haystack = random_string(generator, 3000 + index * 777 + round * 13,
                                                 "abcdefghijklmnoprstuvwxy");
            for (std::size_t insert = 0; insert != 20; ++insert)
                haystack.insert((insert * 997 + round) % haystack.size(), needles[insert % needles.size()]);
            haystacks.push_back(haystack);
        }
        haystacks.push_back("");
        haystacks.push_back("zzzz");
        check_policies_(tier, haystacks, needles, sz_cased_k);
        check_policies_(tier, haystacks, needles, sz_uncased_k);
    }

    // Small alphabets, where hot rows are only a few classes wide: nucleotides with bytes no needle
    // spells mixed in, a two-letter alphabet, and every tier split over them.
    for (std::size_t round = 0; round != scaled_iterations(4); ++round) {
        std::vector<std::string> nucleotides, bits, haystacks, binary_haystacks;
        for (std::size_t index = 0; index != 20 + round * 30; ++index)
            nucleotides.push_back(random_string(generator, 3 + (index + round) % 14, "ACGT"));
        for (std::size_t index = 0; index != 12; ++index)
            bits.push_back(random_string(generator, 1 + index % 9, std::string_view("\x00\x01", 2)));
        for (std::vector<std::string> *vocabulary : {&nucleotides, &bits}) {
            std::sort(vocabulary->begin(), vocabulary->end());
            vocabulary->erase(std::unique(vocabulary->begin(), vocabulary->end()), vocabulary->end());
        }
        for (std::size_t index = 0; index != 3; ++index) {
            std::string haystack = random_string(generator, 1500 + index * 2111 + round * 7, "ACGT");
            for (std::size_t offset = 97; offset < haystack.size(); offset += 389)
                haystack[offset] = "N\n>"[offset % 3];
            haystacks.push_back(haystack);
            binary_haystacks.push_back(random_string(generator, 2000 + index * 333, std::string_view("\x00\x01", 2)));
        }
        haystacks.push_back("ACGTNNACGT\nACG");
        check_policies_(tier, haystacks, nucleotides, sz_cased_k);
        check_policies_(tier, binary_haystacks, bits, sz_cased_k);
        if (round == 0) check_tier_splits_(tier, haystacks, nucleotides, sz_cased_k);
    }

    // Every byte value starts some needle, so no class is shared and a hot row spans 256 columns.
    {
        std::vector<std::string> needles, haystacks;
        for (std::size_t byte = 0; byte != 256; ++byte)
            needles.push_back(std::string(1, (char)byte) + std::string(1, (char)((byte * 7 + 3) & 0xFF)));
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
        for (std::size_t index = 0; index != 3; ++index) {
            std::string haystack(3000 + index * 101, '\0');
            for (std::size_t offset = 0; offset != haystack.size(); ++offset)
                haystack[offset] = (char)((offset * 31 + index * 17 + (offset * offset) % 13) & 0xFF);
            haystacks.push_back(haystack);
        }
        check_policies_(tier, haystacks, needles, sz_cased_k);
    }

    // A vocabulary wide enough to push the double array past its first growth, and deep enough that
    // the failure chains it packs are longer than one edge.
    {
        std::vector<std::string> needles, haystacks;
        for (std::size_t index = 0; index != 400; ++index)
            needles.push_back(random_string(generator, 2 + index % 9, "abcdefghijklmnopqrstuvwxyz"));
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
        for (std::size_t index = 0; index != 8; ++index)
            haystacks.push_back(random_string(generator, 500 + index * 37, "abcdefghijklmnopqrstuvwxyz"));
        check_policies_(tier, haystacks, needles, sz_cased_k);
    }
}

#pragma endregion Substrings

#pragma region Regex

/** A tier's engine builder, workspace sizer and the verbs it answers, so each compiled tier meets
 *  the serial one. */
struct regex_tier_t {
    sz_kernel_regex_engine_init_t init;
    sz_kernel_regex_workspace_t workspace;
    sz_kernel_regex_counts_t counts;
    sz_kernel_regex_search_t search;
    sz_kernel_regex_contains_t contains;
};

/** The smallest workspace @p sizing reports for the haystacks of @p views, and the overflow word
 *  every verb writes, which a CPU tier always clears. */
struct regex_workspace_t {
    heap_vector<sz_byte_t> block {heap_allocator_<sz_byte_t>()};
    sz_size_t overflow = STRINGZILLA_SIZE_MAX;

    regex_workspace_t(sz_kernel_regex_workspace_t sizing, sz_regex_engine_t const *engine,
                      std::vector<sz_string_view_t> const &views) {
        sz_size_t haystacks_bytes = 0;
        sz_workspace_t needed {};
        for (sz_string_view_t const &view : views) haystacks_bytes += view.length;
        expect_equal(sizing(engine, views.size(), haystacks_bytes, &needed, nullptr), sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        expect_equal(block.resize_uninitialized(needed.device.smallest_bytes), status_t::success_k);
    }
    void *data() noexcept { return block.data(); }
    sz_size_t bytes() const noexcept { return block.size(); }
};

/** A tier's rewriting verbs, which the checks that take them skip when null. */
struct regex_rewriting_t {
    sz_kernel_regex_replace_t replace;
    sz_kernel_regex_extract_t extract;
};

/** The serial tier and its rewriting verbs, which every other tier is held to. */
inline regex_tier_t const regex_serial_ {sz_regex_engine_init_serial, sz_regex_workspace_serial, sz_regex_counts_serial,
                                         sz_regex_search_serial, sz_regex_contains_serial};
inline regex_rewriting_t const regex_serial_rewriting_ {sz_regex_replace_serial, sz_regex_extract_serial};

/** A pattern no haystack matches whose start-finding automaton outgrows any budget, tracking every
 *  <tt>a</tt> of the last 17 letters, so a vocabulary holding it starts bit-parallel. */
inline constexpr char regex_past_reverse_budget_k[] = "\x01\\A[ab]{0,16}a";

/** A pattern no haystack matches whose end-finding automaton outgrows any budget, tracking every
 *  <tt>a</tt> of the last 15 letters, so a vocabulary holding it ends through the PikeVM. */
inline constexpr char regex_past_forward_budget_k[] = "\x01[ab]*a[ab]{14}\\z\x01";

/** Compiles @p forcing, then @p patterns, through @p init, the builder of one tier. The forcing
 *  patterns go first, as one matching empty cuts every later pattern from the end-finding DFA. */
inline sz_status_t regex_compile_(sz_kernel_regex_engine_init_t init, std::vector<std::string> const &forcing,
                                  std::vector<std::string> patterns, sz_case_sensitivity_t sensitivity,
                                  sz_allocator_t *allocator, sz_regex_engine_t *engine) {
    patterns.insert(patterns.begin(), forcing.begin(), forcing.end());
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const strings = strings_over_(patterns, views);
    return init(engine, &strings, sensitivity, 0, nullptr, allocator, nullptr);
}

/** Every match @p tier finds, sized by one call and written by a second,
 *  its counts checked against them. */
inline std::vector<substrings_case_t> regex_matches_(regex_tier_t const &tier, sz_regex_engine_t *engine,
                                                     std::vector<std::string> const &haystacks) {
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const strings = strings_over_(haystacks, views);
    regex_workspace_t workspace(tier.workspace, engine, views);
    std::vector<sz_size_t> offsets(haystacks.size() + 1, STRINGZILLA_SIZE_MAX);
    expect_equal(tier.search(engine, &strings, nullptr, 0, offsets.data(), &workspace.overflow, workspace.data(),
                             workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 0);
    std::vector<sz_match_t> matches(offsets.back());
    expect_equal(tier.search(engine, &strings, matches.data(), matches.size(), offsets.data(), &workspace.overflow,
                             workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(offsets.back(), matches.size());

    // A stride of two must leave every other entry alone.
    std::vector<sz_size_t> counts(haystacks.size() * 2, STRINGZILLA_SIZE_MAX);
    expect_equal(tier.counts(engine, &strings, counts.data(), 2 * sizeof(sz_size_t), &workspace.overflow,
                             workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    for (std::size_t index = 0; index != haystacks.size(); ++index) {
        expect_equal(counts[index * 2], offsets[index + 1] - offsets[index]);
        expect_equal(counts[index * 2 + 1], STRINGZILLA_SIZE_MAX);
    }

    std::vector<substrings_case_t> found(matches.size());
    for (std::size_t index = 0; index != matches.size(); ++index)
        found[index] = {matches[index].haystack_index, matches[index].needle_index, matches[index].byte_offset,
                        matches[index].byte_length};
    return found;
}

/** @p found with each pattern index taken back past the @p forcing patterns compiled first. */
inline std::vector<substrings_case_t> regex_unforced_(std::vector<substrings_case_t> found, std::size_t forcing) {
    for (substrings_case_t &match : found) match.needle_index -= forcing;
    return found;
}

/** Every haystack @p replace rewrites, sized by one call and written by a second; a target one byte
 *  short must still report the true offsets. */
inline std::vector<std::string> regex_replaced_(sz_kernel_regex_workspace_t sizing, sz_kernel_regex_replace_t replace,
                                                sz_regex_engine_t *engine, std::vector<std::string> const &haystacks,
                                                std::vector<std::string> const &replacements) {
    std::vector<sz_string_view_t> haystack_views, replacement_views;
    sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
    sz_strings_view_t const replacement_strings = strings_over_(replacements, replacement_views);
    regex_workspace_t workspace(sizing, engine, haystack_views);
    std::vector<sz_size_t> offsets(haystacks.size() + 1, STRINGZILLA_SIZE_MAX), short_offsets = offsets;
    expect_equal(replace(engine, &haystack_strings, &replacement_strings, nullptr, 0, offsets.data(),
                         &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    sz_size_t const total = offsets.back();
    std::string target(total + 1, '\0');
    expect_equal(replace(engine, &haystack_strings, &replacement_strings, &target[0], total ? total - 1 : 0,
                         short_offsets.data(), &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(short_offsets, offsets);
    expect_equal(replace(engine, &haystack_strings, &replacement_strings, &target[0], total, offsets.data(),
                         &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 0);
    std::vector<std::string> rewritten(haystacks.size());
    for (std::size_t index = 0; index != haystacks.size(); ++index)
        rewritten[index] = target.substr(offsets[index], offsets[index + 1] - offsets[index]);
    return rewritten;
}

/** One vocabulary, the haystacks it searches, and every match it must report there. */
struct regex_known_t {
    std::vector<std::string> patterns;
    std::vector<std::string> haystacks;
    std::vector<substrings_case_t> expected;
};

/** Checks @p known through @p tier's own init, then with the bit-parallel
 *  start pass and with the PikeVM forced. */
inline void check_regex_known_(regex_tier_t const &tier, regex_known_t const &known,
                               sz_case_sensitivity_t sensitivity = sz_cased_k) {
    handle_checked_heap_t heap;
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const patterns = strings_over_(known.patterns, views);
    sz_regex_engine_t engine;
    expect_equal(tier.init(&engine, &patterns, sensitivity, 0, nullptr, &heap.allocator, nullptr), sz_success_k);
    expect_equal(regex_matches_(tier, &engine, known.haystacks), known.expected);
    sz_regex_engine_free(&engine, nullptr);
    expect_equal(
        regex_compile_(tier.init, {regex_past_reverse_budget_k}, known.patterns, sensitivity, &heap.allocator, &engine),
        sz_success_k);
    expect_true(engine.positions_words != 0);
    expect_equal(regex_unforced_(regex_matches_(tier, &engine, known.haystacks), 1), known.expected);
    sz_regex_engine_free(&engine, nullptr);
    expect_equal(
        regex_compile_(tier.init, {regex_past_forward_budget_k}, known.patterns, sensitivity, &heap.allocator, &engine),
        sz_success_k);
    expect_equal(engine.forward_rows, nullptr);
    expect_equal(regex_unforced_(regex_matches_(tier, &engine, known.haystacks), 1), known.expected);
    sz_regex_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** Checks the rewrite of @p haystacks through @p tier's own init and with the PikeVM forced. */
inline void check_regex_replace_(regex_tier_t const &tier, sz_kernel_regex_replace_t replace,
                                 std::vector<std::string> const &patterns, std::vector<std::string> const &replacements,
                                 std::vector<std::string> const &haystacks, std::vector<std::string> const &expected,
                                 sz_case_sensitivity_t sensitivity = sz_cased_k) {
    handle_checked_heap_t heap;
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const strings = strings_over_(patterns, views);
    sz_regex_engine_t engine;
    expect_equal(tier.init(&engine, &strings, sensitivity, 0, nullptr, &heap.allocator, nullptr), sz_success_k);
    expect_equal(regex_replaced_(tier.workspace, replace, &engine, haystacks, replacements), expected);
    sz_regex_engine_free(&engine, nullptr);
    std::vector<std::string> const forcing = {regex_past_reverse_budget_k, regex_past_forward_budget_k};
    expect_equal(regex_compile_(tier.init, forcing, patterns, sensitivity, &heap.allocator, &engine), sz_success_k);
    std::vector<std::string> forced_replacements = replacements;
    forced_replacements.insert(forced_replacements.begin(), forcing.size(), std::string());
    expect_equal(regex_replaced_(tier.workspace, replace, &engine, haystacks, forced_replacements), expected);
    sz_regex_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** Every row @p extract locates for @p pattern, sized by one call and written by a second; a
 *  capacity one row short must still report the true offsets and write nothing past it. */
inline std::vector<substrings_case_t> regex_extracted_(sz_kernel_regex_workspace_t sizing,
                                                       sz_kernel_regex_extract_t extract, sz_regex_engine_t *engine,
                                                       std::size_t pattern, std::vector<std::string> const &haystacks) {
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const strings = strings_over_(haystacks, views);
    regex_workspace_t workspace(sizing, engine, views);
    std::vector<sz_size_t> offsets(haystacks.size() + 1, STRINGZILLA_SIZE_MAX), short_offsets = offsets;
    expect_equal(extract(engine, &strings, pattern, nullptr, 0, offsets.data(), &workspace.overflow, workspace.data(),
                         workspace.bytes(), nullptr),
                 sz_success_k);
    sz_size_t const total = offsets.back(), short_capacity = total ? total - 1 : 0;
    std::vector<sz_match_t> rows(total + 1);
    rows[short_capacity].haystack_index = 12345;
    expect_equal(extract(engine, &strings, pattern, rows.data(), short_capacity, short_offsets.data(),
                         &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_true(short_offsets == offsets && rows[short_capacity].haystack_index == 12345);
    expect_equal(extract(engine, &strings, pattern, rows.data(), total, offsets.data(), &workspace.overflow,
                         workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 0);
    expect_equal(offsets, short_offsets);
    std::vector<substrings_case_t> found(total);
    for (std::size_t index = 0; index != total; ++index) {
        found[index] = {rows[index].haystack_index, rows[index].needle_index, rows[index].byte_offset,
                        rows[index].byte_length};
        expect_true(offsets[found[index].haystack_index] <= index && index < offsets[found[index].haystack_index + 1]);
    }
    return found;
}

/** Checks the rows of @p pattern's first match per haystack through @p tier's own init
 *  and with the PikeVM forced. */
inline void check_regex_extract_(regex_tier_t const &tier, sz_kernel_regex_extract_t extract,
                                 std::vector<std::string> const &patterns, std::size_t pattern,
                                 std::vector<std::string> const &haystacks,
                                 std::vector<substrings_case_t> const &expected,
                                 sz_case_sensitivity_t sensitivity = sz_cased_k) {
    handle_checked_heap_t heap;
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const strings = strings_over_(patterns, views);
    sz_regex_engine_t engine;
    expect_equal(tier.init(&engine, &strings, sensitivity, 0, nullptr, &heap.allocator, nullptr), sz_success_k);
    expect_equal(regex_extracted_(tier.workspace, extract, &engine, pattern, haystacks), expected);
    sz_regex_engine_free(&engine, nullptr);
    expect_equal(regex_compile_(tier.init, {regex_past_reverse_budget_k, regex_past_forward_budget_k}, patterns,
                                sensitivity, &heap.allocator, &engine),
                 sz_success_k);
    expect_equal(regex_extracted_(tier.workspace, extract, &engine, pattern + 2, haystacks), expected);
    sz_regex_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** The same vocabulary through @p tier and through the serial tier with @p forcing before it,
 *  whose rewrites and the groups of the first pattern must agree too. */
inline void check_regex_against_serial_(regex_tier_t const &tier, regex_rewriting_t const &rewriting,
                                        std::vector<std::string> const &patterns,
                                        std::vector<std::string> const &haystacks, sz_case_sensitivity_t sensitivity,
                                        std::vector<std::string> const &forcing) {
    handle_checked_heap_t heap;
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const strings = strings_over_(patterns, views);
    sz_regex_engine_t engine, reference;
    expect_equal(tier.init(&engine, &strings, sensitivity, 0, nullptr, &heap.allocator, nullptr), sz_success_k);
    expect_equal(regex_compile_(regex_serial_.init, forcing, patterns, sensitivity, &heap.allocator, &reference),
                 sz_success_k);
    expect_equal(regex_matches_(tier, &engine, haystacks),
                 regex_unforced_(regex_matches_(regex_serial_, &reference, haystacks), forcing.size()));
    if (rewriting.replace) {
        std::vector<std::string> const replacements(patterns.size(), "<$1|$0>");
        std::vector<std::string> const reference_replacements(forcing.size() + patterns.size(), "<$1|$0>");
        expect_equal(regex_replaced_(tier.workspace, rewriting.replace, &engine, haystacks, replacements),
                     regex_replaced_(regex_serial_.workspace, regex_serial_rewriting_.replace, &reference, haystacks,
                                     reference_replacements));
    }
    if (rewriting.extract)
        expect_equal(regex_extracted_(tier.workspace, rewriting.extract, &engine, 0, haystacks),
                     regex_extracted_(regex_serial_.workspace, regex_serial_rewriting_.extract, &reference,
                                      forcing.size(), haystacks));
    sz_regex_engine_free(&engine, nullptr);
    sz_regex_engine_free(&reference, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** Known answers on leftmost-first priority, greed, anchors, boundaries, UTF-8, empty matches, case
 *  folding, refusals, capacities, rewriting and groups. */
inline void check_regex_unit_(regex_tier_t const &tier, regex_rewriting_t const &rewriting = {}) {
    sz_case_sensitivity_t const uncased = sz_uncased_k;

    // Priority across patterns: at one start the lower index wins, whatever the length.
    check_regex_known_(tier, {{"abc", "ab"}, {"abcab"}, expected_matches_t {{0, 0, 0, 3}, {0, 1, 3, 2}}});
    check_regex_known_(tier, {{"ab", "abc"}, {"abc"}, expected_matches_t {{0, 0, 0, 2}}});
    check_regex_known_(tier, {{"b", "ab"}, {"ab"}, expected_matches_t {{0, 1, 0, 2}}});

    // Lazy against greedy, and `(?U)` swapping them.
    check_regex_known_(tier, {{"a+?"}, {"aaa"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 1, 1}, {0, 0, 2, 1}}});
    check_regex_known_(tier, {{"a{2,3}"}, {"aaaaa"}, expected_matches_t {{0, 0, 0, 3}, {0, 0, 3, 2}}});
    check_regex_known_(tier, {{"(?U)a+"}, {"aa"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 1, 1}}});
    check_regex_known_(tier, {{"<.*?>"}, {"<a><b>"}, expected_matches_t {{0, 0, 0, 3}, {0, 0, 3, 3}}});

    // Alternation order inside one pattern.
    check_regex_known_(tier, {{"a|ab"}, {"ab"}, expected_matches_t {{0, 0, 0, 1}}});
    check_regex_known_(tier, {{"ab|a"}, {"ab"}, expected_matches_t {{0, 0, 0, 2}}});

    // Anchors with and without `(?m)`.
    check_regex_known_(tier, {{"^a"}, {"a\na"}, expected_matches_t {{0, 0, 0, 1}}});
    check_regex_known_(tier, {{"(?m)^a"}, {"a\na"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 2, 1}}});
    check_regex_known_(tier, {{"(?m)a$"}, {"a\na"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 2, 1}}});
    check_regex_known_(tier, {{"\\Aa|a\\z"}, {"aba"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 2, 1}}});
    check_regex_known_(tier, {{"(?m)^$"}, {"\n\n"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 2, 0}}});

    // ASCII word boundaries, where a non-ASCII codepoint is no word byte.
    check_regex_known_(tier, {{"\\bab\\b"}, {"ab ab_ abc ab"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 11, 2}}});
    check_regex_known_(tier, {{"\\b"}, {"ab"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 2, 0}}});
    check_regex_known_(tier, {{"\\b\xC3\xA9"}, {"a\xC3\xA9 \xC3\xA9"}, expected_matches_t {{0, 0, 1, 2}}});

    // Classes and the dot consume whole codepoints.
    check_regex_known_(tier, {{"[\xD0\xB0-\xD1\x8F]+"},
                              {"abc \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xD0\xBC\xD0\xB8\xD1\x80"},
                              expected_matches_t {{0, 0, 4, 12}, {0, 0, 17, 6}}});
    check_regex_known_(tier, {{"."}, {"\xC3\xA9\n\xE2\x82\xAC"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 3, 3}}});
    check_regex_known_(
        tier,
        {{"\\x{1F600}"}, {"a\xF0\x9F\x98\x80" "b"}, expected_matches_t {{0, 0, 1, 4}}}); // "\x80b" would be one escape
    check_regex_known_(tier, {{"\\W"}, {"a\xE2\x82\xAC_"}, expected_matches_t {{0, 0, 1, 3}}});

    // Unicode properties: general categories by one letter or in braces, under counted repetitions,
    // negated, inside classes, and scripts, where the prolonged sound mark U+30FC is Common.
    check_regex_known_(tier, {{"\\p{Lu}\\p{Ll}+"},
                              {"Hello W\xC3\xB6rld \xC3\x89T\xC3\x89 \xC7\x84" // "\x84e" would be one escape
                               "emal \xC7\x85"                                 // "\x85e" would be one escape
                               "emal \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82"},
                              expected_matches_t {{0, 0, 0, 5}, {0, 0, 6, 6}, {0, 0, 19, 6}, {0, 0, 33, 12}}});
    check_regex_known_(tier, {{"\\pN{1,3}"},
                              {"12345 \xD9\xA3\xD9\xA4\xD9\xA5 \xE2\x85\xAB\xC2\xBD"},
                              expected_matches_t {{0, 0, 0, 3}, {0, 0, 3, 2}, {0, 0, 6, 6}, {0, 0, 13, 5}}});
    check_regex_known_(tier, {{"\\P{N}+"}, {"ab12 cd\xC2\xBD"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 4, 3}}});
    check_regex_known_(tier, {{"[\\p{Lu}\\d]+"}, {"aB3c\xC3\x89"}, expected_matches_t {{0, 0, 1, 2}, {0, 0, 4, 2}}});
    check_regex_known_(
        tier, {{"[\\p{Han}\\p{Hiragana}\\p{Katakana}]+|\\p{Hangul}+"},
               {"\xE6\x9D\xB1\xE4\xBA\xAC\xE3\x82\xBF\xE3\x83\xAF\xE3\x83\xBC\xE3\x81\xB8 " // Han, Katakana, Hiragana
                "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4 abc"},
               expected_matches_t {{0, 0, 0, 12}, {0, 0, 15, 3}, {0, 0, 19, 9}}});

    // Nested classes and `&&` intersections, a negation applying to the whole intersection.
    check_regex_known_(tier, {{"[\\p{L}&&[^\\p{Han}]]+"},
                              {"abc\xE6\xBC\xA2\xE5\xAD\x97" "def"}, // "\x97d" would be one escape
                              expected_matches_t {{0, 0, 0, 3}, {0, 0, 9, 3}}});
    check_regex_known_(tier, {{"[a-z&&[^aeiou]]+"}, {"strength"}, expected_matches_t {{0, 0, 0, 3}, {0, 0, 4, 4}}});
    check_regex_known_(tier, {{"[^a-z&&[^b]]"}, {"abc1"}, expected_matches_t {{0, 0, 1, 1}, {0, 0, 3, 1}}});
    check_regex_known_(tier, {{"[[ab][cd]]+"}, {"abcde"}, expected_matches_t {{0, 0, 0, 4}}});
    check_regex_known_(tier, {{"[a&&b&&c&&c]"}, {"abc"}, expected_matches_t {}});
    check_regex_known_(tier, {{"[a-c&&b-d&&c-e]"}, {"abcde"}, expected_matches_t {{0, 0, 2, 1}}});
    check_regex_known_(tier, {{"[&a&&&]"}, {"a&b"}, expected_matches_t {{0, 0, 1, 1}}});
    check_regex_known_(tier, {{"[a&b&&&]"}, {"a&b"}, expected_matches_t {{0, 0, 1, 1}}});

    // Unicode whitespace: `\s`, `[^\s…]` and `\p{Zs}` take the no-break space, `\v` and U+3000.
    check_regex_known_(
        tier, {{"\\s+"},
               {"a\xC2\xA0\x0B" "b\xE3\x80\x80" "c\xC2\x85" "d"}, // "\x0Bb", "\x80c", "\x85d" would be one escape
               expected_matches_t {{0, 0, 1, 3}, {0, 0, 5, 3}, {0, 0, 9, 2}}});
    check_regex_known_(tier, {{"[^\\s\\p{N}]+"},
                              {"a1 b\xC2\xA0" "c\xD9\xA3" "d"}, // "\xA0c" and "\xA3d" would be one escape
                              expected_matches_t {{0, 0, 0, 1}, {0, 0, 3, 1}, {0, 0, 6, 1}, {0, 0, 9, 1}}});
    check_regex_known_(tier,
                       {{"\\s+(?!\\S)|\\s+"},
                        {"a \xC2\xA0 b\xE2\x80\x83\xE2\x80\x83" "c "}, // "\x83c" would be one escape
                        expected_matches_t {{0, 0, 1, 3}, {0, 0, 4, 1}, {0, 0, 6, 3}, {0, 0, 9, 3}, {0, 0, 13, 1}}});
    check_regex_known_(tier, {{"\\p{Zs}+"},
                              {"a\xC2\xA0\xE2\x80\x83" "b c"}, // "\x83b" would be one escape
                              expected_matches_t {{0, 0, 1, 5}, {0, 0, 7, 1}}});

    // Scoped and inline `(?i)` in a cased engine: a codepoint matches whatever folds as it does,
    // the long `s` and the Kelvin sign among them, and a negated class folds before it complements.
    check_regex_known_(tier, {{"(?i:'s|'t|'re)"},
                              {"IT'S it'\xC5\xBF we'RE 'T 'x"},
                              expected_matches_t {{0, 0, 2, 2}, {0, 0, 7, 3}, {0, 0, 13, 3}, {0, 0, 17, 2}}});
    check_regex_known_(tier,
                       {{"(?i)k"}, {"kK\xE2\x84\xAAx"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 1, 1}, {0, 0, 2, 3}}});
    check_regex_known_(tier, {{"(?i)[^k]"}, {"kK\xE2\x84\xAAx"}, expected_matches_t {{0, 0, 5, 1}}});
    check_regex_known_(
        tier, {{"(?i)[k&&K]"}, {"kK\xE2\x84\xAAx"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 1, 1}, {0, 0, 2, 3}}});
    check_regex_known_(
        tier, {{"(?i)\xC3\x9F"}, {"\xC3\x9F \xE1\xBA\x9E ss"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 3, 3}}});
    check_regex_known_(tier, {{"a(?i)b"}, {"aB AB ab"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 6, 2}}});
    check_regex_known_(tier, {{"(?i)."}, {"\xE2\x84\xAA\xC3\x9F\n"}, expected_matches_t {{0, 0, 0, 3}, {0, 0, 3, 2}}});
    check_regex_known_(tier, {{"(?i)[^a]"}, {"aAb\xE1\xBA\x9E"}, expected_matches_t {{0, 0, 2, 1}, {0, 0, 3, 3}}});
    check_regex_known_(tier, {{"\\p{Lu}+"}, {"Ab"}, expected_matches_t {{0, 0, 0, 2}}}, uncased);
    check_regex_known_(tier, {{"\\P{Lu}"}, {"\xE1\xBA\x9E", "ss"}, expected_matches_t {}}, uncased);

    // Empty matches: never where the previous match ended, nor before a continuation byte.
    check_regex_known_(tier, {{""}, {"ab"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 2, 0}}});
    check_regex_known_(tier, {{"a*"}, {"baaa"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 1, 3}}});
    check_regex_known_(tier, {{"a*"}, {"\xC3\xA9"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 2, 0}}});
    check_regex_known_(tier, {{"a*"}, {"a\x80"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 2, 0}}});
    check_regex_known_(tier, {{"ab|a|"}, {"ab\x80"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 3, 0}}});
    check_regex_known_(
        tier, {{"a+"}, {"a\x80" "a"}, expected_matches_t {{0, 0, 0, 1}, {0, 0, 2, 1}}}); // "\x80a" would be one escape
    check_regex_known_(tier, {{"."}, {"\xFF" "a"}, expected_matches_t {{0, 0, 1, 1}}});  // "\xFFa" would be one escape

    // Several haystacks, the empty one among them.
    check_regex_known_(tier, {{"b"}, {"", "b", "abba"}, expected_matches_t {{1, 0, 0, 1}, {2, 0, 1, 1}, {2, 0, 2, 1}}});

    // A proximity vocabulary, whose start-finding automaton explodes with the gap.
    check_regex_known_(tier, {{"\\b(?:error|warning)\\b.{0,8}\\b(?:disk|memory)\\b"},
                              {"error: disk full; warning about memory; fatal disk"},
                              expected_matches_t {{0, 0, 0, 11}, {0, 0, 18, 20}}});

    // A gap under an unbounded repetition explodes the end-finding DFA, so walks run the PikeVM.
    {
        handle_checked_heap_t heap;
        std::vector<std::string> const exploding {"(?:[a-c ]{1,14}.{0,13}\\s)*a"};
        std::vector<sz_string_view_t> views;
        sz_strings_view_t const patterns = strings_over_(exploding, views);
        sz_regex_engine_t engine;
        expect_equal(tier.init(&engine, &patterns, sz_cased_k, 0, nullptr, &heap.allocator, nullptr), sz_success_k);
        expect_equal(engine.forward_rows, nullptr);
        expect_equal(regex_matches_(tier, &engine, {"abc abc ab\na", "b c a", "    a\n", "xyz"}),
                     expected_matches_t({{0, 0, 0, 12}, {1, 0, 0, 5}, {2, 0, 0, 5}}));
        sz_regex_engine_free(&engine, nullptr);
        expect_equal(heap.live_allocations, 0);
    }

    // Case folding: `ß` folds to `ss`, the Kelvin sign to `k`, and a match inside one codepoint's
    // folds snaps outward to the whole codepoint, the search resuming past it.
    check_regex_known_(tier,
                       {{"\xC3\x9F"},
                        {"ss", "SS", "\xC3\x9F", "\xE1\xBA\x9E", "STRASSE"},
                        expected_matches_t {{0, 0, 0, 2}, {1, 0, 0, 2}, {2, 0, 0, 2}, {3, 0, 0, 3}, {4, 0, 4, 2}}},
                       uncased);
    check_regex_known_(tier, {{"s"}, {"\xC3\x9Fs"}, expected_matches_t {{0, 0, 0, 2}, {0, 0, 2, 1}}}, uncased);
    check_regex_known_(tier, {{"sx"}, {"\xC3\x9Fx"}, expected_matches_t {{0, 0, 0, 3}}}, uncased);
    check_regex_known_(
        tier,
        {{"\xE2\x84\xAA"}, {"k", "K", "\xE2\x84\xAA"}, expected_matches_t {{0, 0, 0, 1}, {1, 0, 0, 1}, {2, 0, 0, 3}}},
        uncased);
    check_regex_known_(
        tier, {{"[a-z]+"}, {"\xE2\x84\xAA" "elvin"}, expected_matches_t {{0, 0, 0, 8}}}, // "\xAAe" would be one escape
        uncased);
    check_regex_known_(tier, {{"Hello"}, {"hELLO world HeLLo"}, expected_matches_t {{0, 0, 0, 5}, {0, 0, 12, 5}}},
                       uncased);

    // A class matches the multi-codepoint folds of its members,
    // a negated class the single-codepoint ones only.
    check_regex_known_(tier, {{"[\xC3\x9F]"}, {"ss", "s", "\xC3\x9F"}, expected_matches_t {{0, 0, 0, 2}, {2, 0, 0, 2}}},
                       uncased);
    check_regex_known_(tier, {{"[^\xC3\x9F]"}, {"\xC3\x9F", "a"}, expected_matches_t {{0, 0, 0, 2}, {1, 0, 0, 1}}},
                       uncased);

    // Boundaries are judged on folded bytes, and no empty match falls inside one codepoint's folds.
    check_regex_known_(tier, {{"\\b"}, {"\xC3\x9F"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 2, 0}}}, uncased);
    check_regex_known_(tier, {{"a\\b"}, {"a\xC3\x9F", "a\xC3\xA9"}, expected_matches_t {{1, 0, 0, 1}}}, uncased);
    check_regex_known_(tier, {{""}, {"\xC3\x9F"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 2, 0}}}, uncased);

    // Skipping dead bytes down to offset 0, the start pass still judges the empty match by byte 0.
    check_regex_known_(tier, {{"\\b^"}, {"b  ", "  b"}, expected_matches_t {{0, 0, 0, 0}}}, uncased);

    // Lookarounds: an excluding line filter, a price after a dollar, whitespace not followed by a
    // word as GPT tokenizers split it, chained password rules, a nested pair, a negative lookbehind
    // at the haystack's start, lookarounds beside `\b`, and folded text.
    check_regex_known_(
        tier, {{"(?m)^(?!.*foo).*$"}, {"bar\nfoo bar\nbaz\nfood"}, expected_matches_t {{0, 0, 0, 3}, {0, 0, 12, 3}}});
    check_regex_known_(tier,
                       {{"(?<=\\$)\\d+"}, {"cost $42 and 7 or $8"}, expected_matches_t {{0, 0, 6, 2}, {0, 0, 19, 1}}});
    check_regex_known_(
        tier, {{"\\s+(?!\\S)"}, {"a  b   \nc "}, expected_matches_t {{0, 0, 1, 1}, {0, 0, 4, 3}, {0, 0, 9, 1}}});
    check_regex_known_(tier, {{"^(?=.*\\d)(?=.*[a-z])(?=.*[A-Z]).{8,}\\z"},
                              {"Passw0rdX", "password1", "Sh0rt", "NODIGITS"},
                              expected_matches_t {{0, 0, 0, 9}}});
    check_regex_known_(tier, {{"a(?=b(?!c))"}, {"abc abd ab"}, expected_matches_t {{0, 0, 4, 1}, {0, 0, 8, 1}}});
    check_regex_known_(tier, {{"(?<!a)b"}, {"bab", "ab"}, expected_matches_t {{0, 0, 0, 1}}});
    check_regex_known_(tier,
                       {{"\\b(?=\\d)\\w+\\b(?!-)"}, {"12-34 56 a7"}, expected_matches_t {{0, 0, 3, 2}, {0, 0, 6, 2}}});
    check_regex_known_(tier,
                       {{"stra\xC3\x9F" "e(?=\\d)"},              // "\x9Fe" would be one escape
                        {"STRASSE1 strasse 2 Stra\xC3\x9F" "e3"}, // "\x9Fe" would be one escape
                        expected_matches_t {{0, 0, 0, 7}, {0, 0, 19, 7}}},
                       uncased);

    // One-byte lookarounds, which a table fills, at both edges and beside a multi-byte codepoint,
    // and StringWars' lookaround vocabulary, whose five lookarounds all become DFA columns on CPUs.
    check_regex_known_(
        tier,
        {{"(?<!x)abc"}, {"abc", "xabc", "abcabc"}, expected_matches_t {{0, 0, 0, 3}, {2, 0, 0, 3}, {2, 0, 3, 3}}});
    check_regex_known_(tier, {{"abc(?!x)"}, {"abc", "abcx"}, expected_matches_t {{0, 0, 0, 3}}});
    check_regex_known_(tier, {{"(?<![a-z])\\d"},
                              {"\xC3\xA9" "1", "a1"}, // "\xA91" would be one escape
                              expected_matches_t {{0, 0, 2, 1}}});
    check_regex_known_(tier, {{"(?<=\\$)[0-9]+(?:\\.[0-9]{2})?", "[0-9]+(?=%)", "[A-Z][a-z]+(?= [A-Z][a-z]+)",
                               "(?<![A-Za-z])[A-Z]{2,}(?![a-z])"},
                              {"The US Federal Reserve raised rates 5% to $12.50 at NASA.", "$7", "NASA"},
                              expected_matches_t {{0, 3, 4, 2},
                                                  {0, 2, 7, 7},
                                                  {0, 1, 36, 1},
                                                  {0, 0, 43, 5},
                                                  {0, 3, 52, 4},
                                                  {1, 0, 1, 1},
                                                  {2, 3, 0, 4}}});

    // Kilobyte haystacks split into windows and body stretches, each entered with a guessed state:
    // a body or a pattern whose partial match spans every stretch, so a walk settles each guess,
    // matches straddling a stretch's edge or at a haystack's edge, and one-byte lookarounds on both
    // sides of the edges of 64-byte blocks.
    std::string const run_3000(3000, 'b'), run_1500(1500, 'b'), dots_1021(1021, '.'), dots_2043(2043, '.');
    check_regex_known_(tier, {{"(?<=a[^\n]*)z", "y(?![^\n]*a)"},
                              {"a" + run_3000 + "z", run_3000 + "z", "a" + run_3000 + "\n" + run_3000 + "z",
                               "y" + run_3000 + "a", "y" + run_3000, "y" + run_3000 + "\na"},
                              expected_matches_t {{0, 0, 3001, 1}, {4, 1, 0, 1}, {5, 1, 0, 1}}});
    check_regex_known_(tier, {{"a[^\n]*z", "\"[^\"]*\""},
                              {"a" + run_3000 + "z", run_1500 + "a" + run_1500 + "z" + run_1500,
                               "a" + run_3000 + "\n" + run_3000 + "z", "\"" + run_3000 + "\"" + run_3000},
                              expected_matches_t {{0, 0, 0, 3002}, {1, 0, 1500, 1502}, {3, 1, 0, 3002}}});
    check_regex_known_(
        tier, {{"[A-Z][a-z]+(?= [A-Z][a-z]+)"},
               {"Ab Cd Ef gh", "." + dots_1021 + "Ab Cd" + dots_1021, dots_2043 + "Ab Cd", "Ab Cd" + dots_2043},
               expected_matches_t {{0, 0, 0, 2}, {0, 0, 3, 2}, {1, 0, 1022, 2}, {2, 0, 2043, 2}, {3, 0, 0, 2}}});
    check_regex_known_(tier, {{"(?<=\\$)[0-9]+", "(?<![a-z])[A-Z](?![a-z])"},
                              {std::string(63, '.') + "$12" + std::string(60, '.') + "$7", std::string(127, '.') + "$5",
                               std::string(64, '.') + "Q" + std::string(63, '.') + "Rb"},
                              expected_matches_t {{0, 0, 64, 2}, {0, 0, 127, 1}, {1, 0, 128, 1}, {2, 1, 64, 1}}});

    // Vocabularies whose matches start with a few literal bytes skip to them: candidates straddling
    // vector blocks or near the haystack's end, overlapping candidates, prefixes past a lookbehind,
    // a word boundary or a multi-byte codepoint, and vocabularies that cannot skip, as uncased ones
    // and those matching empty strings.
    std::string const padding_30(30, ' '), padding_59(59, ' ');
    check_regex_known_(tier,
                       {{"government", "minister", "president", "police"},
                        {padding_59 + "government" + padding_30 + "police", padding_30 + "minister", "polic", "police"},
                        expected_matches_t {{0, 0, 59, 10}, {0, 3, 99, 6}, {1, 1, 30, 8}, {3, 3, 0, 6}}});
    check_regex_known_(tier,
                       {{"abcd", "bcde", "cd"}, {"abcde", "xbcdex"}, expected_matches_t {{0, 0, 0, 4}, {1, 1, 1, 4}}});
    check_regex_known_(
        tier, {{"aab"}, {"aaab", std::string(70, 'a') + "b"}, expected_matches_t {{0, 0, 1, 3}, {1, 0, 68, 3}}});
    check_regex_known_(tier, {{"president"}, {"prepresident"}, expected_matches_t {{0, 0, 3, 9}}});
    check_regex_known_(tier, {{"(?<=a)bc"}, {"bc", "abc"}, expected_matches_t {{1, 0, 1, 2}}});
    check_regex_known_(tier, {{"\\bgov"}, {"xgov gov"}, expected_matches_t {{0, 0, 5, 3}}});
    check_regex_known_(tier, {{"\xE2\x82\xACuro"},
                              {"a\xE2\x82\xACuro\xE2\x82\xAC\xE2\x82\xACuro"},
                              expected_matches_t {{0, 0, 1, 6}, {0, 0, 10, 6}}});
    check_regex_known_(
        tier, {{"government", "police"}, {"GOVERNMENT Police"}, expected_matches_t {{0, 0, 0, 10}, {0, 1, 11, 6}}},
        uncased);
    check_regex_known_(tier,
                       {{"kelvin"},
                        {"\xE2\x84\xAA" "elvin"}, // "\xAAe" would be one escape
                        expected_matches_t {{0, 0, 0, 8}}},
                       uncased);
    check_regex_known_(
        tier, {{"", "abc"}, {"abc"}, expected_matches_t {{0, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 2, 0}, {0, 0, 3, 0}}});
    check_regex_known_(tier, {{"abc", "x*"}, {"abc"}, expected_matches_t {{0, 0, 0, 3}}});

    // Refusals name the first malformed pattern, and an empty vocabulary is refused at zero;
    // a lookaround holds no capturing group, and a vocabulary no more lookarounds than look
    // bits are left.
    {
        struct refused_patterns_t {
            std::vector<std::string> patterns;
            sz_size_t index;
        };
        handle_checked_heap_t heap;
        std::string many_lookaheads;
        for (std::size_t index = 0; index <= sz_regex_lookarounds_limit_k; ++index) many_lookaheads += "(?=a)";
        for (refused_patterns_t const &refusal : std::vector<refused_patterns_t> {{{}, 0},
                                                                                  {{"a", "(b"}, 1},
                                                                                  {{"a", "b", "(?x)a"}, 2},
                                                                                  {{"(a)\\1"}, 0},
                                                                                  {{"(?=(a))"}, 0},
                                                                                  {{"a", many_lookaheads}, 1},
                                                                                  {{"\\p{Greek}"}, 0},
                                                                                  {{"\\p{L"}, 0},
                                                                                  {{"[\\p{L}-z]"}, 0},
                                                                                  {{"a**"}, 0},
                                                                                  {{"\xFF"}, 0},
                                                                                  {{"[a--b]"}, 0},
                                                                                  {{"[&&a]"}, 0},
                                                                                  {{"[a&&]b]"}, 0},
                                                                                  {{"[a&&b&&]"}, 0},
                                                                                  {{"[a&&&&b]"}, 0},
                                                                                  {{"(?P<n>a)(?P<n>b)"}, 0},
                                                                                  {{"(?:a{100}){100}"}, 0}}) {
            std::vector<sz_string_view_t> views;
            sz_strings_view_t const patterns = strings_over_(refusal.patterns, views);
            sz_regex_engine_t engine;
            sz_size_t malformed = STRINGZILLA_SIZE_MAX;
            expect_equal(tier.init(&engine, &patterns, sz_cased_k, 0, &malformed, &heap.allocator, nullptr),
                         sz_invalid_syntax_k);
            expect_equal(malformed, refusal.index);
        }
        // An uncased engine folds every haystack, so no scope of it matches case.
        std::vector<std::string> const cased_scope {"(?-i:a)"};
        std::vector<sz_string_view_t> views;
        sz_strings_view_t const patterns = strings_over_(cased_scope, views);
        sz_regex_engine_t engine;
        expect_equal(tier.init(&engine, &patterns, uncased, 0, nullptr, &heap.allocator, nullptr), sz_invalid_syntax_k);
        expect_equal(heap.live_allocations, 0);
    }

    // Capacities: offsets stay true whatever fits, and nothing is written past the capacity.
    {
        handle_checked_heap_t heap;
        std::vector<std::string> const patterns {"a", "b+"};
        std::vector<std::string> const haystacks {std::string(50, 'a'), "", "xbbbx", std::string(30, 'a') + "b"};
        std::vector<sz_string_view_t> pattern_views, haystack_views;
        sz_strings_view_t const pattern_strings = strings_over_(patterns, pattern_views);
        sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
        sz_regex_engine_t engine;
        expect_equal(tier.init(&engine, &pattern_strings, sz_cased_k, 0, nullptr, &heap.allocator, nullptr),
                     sz_success_k);
        std::vector<substrings_case_t> const all = regex_matches_(tier, &engine, haystacks);
        regex_workspace_t workspace(tier.workspace, &engine, haystack_views);
        expect_equal(all.size(), 82);
        for (std::size_t capacity : {std::size_t(0), std::size_t(1), std::size_t(3), std::size_t(16), std::size_t(63),
                                     std::size_t(65), all.size() + 64}) {
            std::vector<sz_match_t> output(capacity + 1);
            for (sz_match_t &match : output) match.haystack_index = 12345;
            std::vector<sz_size_t> offsets(haystacks.size() + 1, 777);
            expect_equal(tier.search(&engine, &haystack_strings, capacity ? output.data() : nullptr, capacity,
                                     offsets.data(), &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                         sz_success_k);
            expect_equal(offsets, std::vector<sz_size_t>({0, 50, 50, 51, 82}));
            for (std::size_t index = 0; index != min_of(capacity, all.size()); ++index)
                expect_true(output[index].byte_offset == all[index].byte_offset &&
                            output[index].haystack_index == all[index].haystack_index);
            for (std::size_t index = min_of(capacity, all.size()); index <= capacity; ++index)
                expect_equal(output[index].haystack_index, 12345);
        }
        sz_regex_engine_free(&engine, nullptr);
        expect_equal(heap.live_allocations, 0);
    }

    if (rewriting.replace) {
        // Replacements name groups by number or name, `$$` is one dollar, a missing group is empty.
        check_regex_replace_(tier, rewriting.replace, {"(\\w+)@(\\w+)", "\\d+"}, {"$2 at $1", "#"},
                             {"mail bob@host and 42", ""}, {"mail host at bob and #", ""});
        check_regex_replace_(tier, rewriting.replace, {"(?P<user>\\w+)@(?P<host>\\w+)"}, {"${host}/${user}"},
                             {"bob@host!"}, {"host/bob!"});
        check_regex_replace_(tier, rewriting.replace, {"(a)(b)"}, {"[$$|$0|$9|${missing}|$x|$1a|${2}]"}, {"ab"},
                             {"[$|ab|||$x|aa|b]"});

        // A group that took no part is empty, and a repeated group keeps its last iteration.
        check_regex_replace_(tier, rewriting.replace, {"(a)|(b)"}, {"[$1|$2]"}, {"ab"}, {"[a|][|b]"});
        check_regex_replace_(tier, rewriting.replace, {"(a)*"}, {"<$1>"}, {"aaab"}, {"<a>b<>"});

        // Groups read across a lookaround, whose bits the group walk reads as the search did.
        check_regex_replace_(tier, rewriting.replace, {"(?<=\\$)(\\d+)"}, {"<$1>"}, {"$12 and 34"}, {"$<12> and 34"});

        // Uncased groups snap outward to whole codepoints, as matches do, while a codepoint is
        // rewritten only where the pattern matched all of it, and then once.
        check_regex_replace_(tier, rewriting.replace, {"(s)s(t)"}, {"$2$1"}, {"\xC3\x9FT"}, {"T\xC3\x9F"}, uncased);
        check_regex_replace_(tier, rewriting.replace, {"(s)(t)"}, {"$2$1"}, {"\xC3\x9FT"}, {"\xC3\x9FT"}, uncased);
        check_regex_replace_(tier, rewriting.replace, {"ss"}, {"*"}, {"s\xC3\x9Fx"}, {"s*x"}, uncased);
        check_regex_replace_(tier, rewriting.replace, {"s"}, {"*"}, {"\xC3\x9F", "\xEF\xAC\x86"}, {"*", "\xEF\xAC\x86"},
                             uncased);
        check_regex_replace_(tier, rewriting.replace, {"."}, {"*"}, {"a\xC3\x9F", "\xEF\xAC\x83"}, {"**", "*"},
                             uncased);
    }

    if (rewriting.extract) {
        // The first match of the pattern in each haystack, whatever the other patterns match: a row
        // for the whole match, then one per group that took part, so a group left out differs from
        // an empty one.
        check_regex_extract_(tier, rewriting.extract, {"(\\d+)-(\\d+)", "x(y)?"}, 0,
                             {"a 12-34 b 5-6", "none", "x", "xy"},
                             expected_matches_t {{0, 0, 2, 5}, {0, 1, 2, 2}, {0, 2, 5, 2}});
        check_regex_extract_(tier, rewriting.extract, {"(\\d+)-(\\d+)", "x(y)?"}, 1,
                             {"a 12-34 b 5-6", "none", "x", "xy"},
                             expected_matches_t {{2, 0, 0, 1}, {3, 0, 0, 2}, {3, 1, 1, 1}});
        check_regex_extract_(tier, rewriting.extract, {"x(y*)"}, 0, {"x"},
                             expected_matches_t {{0, 0, 0, 1}, {0, 1, 1, 0}});

        // A match another pattern wins at the same start is not one.
        check_regex_extract_(tier, rewriting.extract, {"ab", "(a)b"}, 1, {"ab", "b"}, expected_matches_t {});
        check_regex_extract_(
            tier, rewriting.extract, {"(?P<k>K)(\\w)"}, 0,
            {"\xE2\x84\xAA" "a", "ka", "x"}, // "\xAAa" would be one escape
            expected_matches_t {{0, 0, 0, 4}, {0, 1, 0, 3}, {0, 2, 3, 1}, {1, 0, 0, 2}, {1, 1, 0, 1}, {1, 2, 1, 1}},
            uncased);
    }

    // A CPU tier refuses any stream, and the serial tier an engine another tier built.
    {
        handle_checked_heap_t heap;
        std::vector<std::string> const patterns {"ab"}, haystacks {"abab"};
        std::vector<sz_string_view_t> pattern_views, haystack_views;
        sz_strings_view_t const pattern_strings = strings_over_(patterns, pattern_views);
        sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
        sz_regex_engine_t engine;
        expect_equal(tier.init(&engine, &pattern_strings, sz_cased_k, 0, nullptr, &heap.allocator, nullptr),
                     sz_success_k);
        regex_workspace_t workspace(tier.workspace, &engine, haystack_views);
        sz_size_t count = 0;
        expect_equal(tier.counts(&engine, &haystack_strings, &count, sizeof(count), &workspace.overflow,
                                 workspace.data(), workspace.bytes(), reinterpret_cast<sz_stream_t>(&count)),
                     sz_device_memory_mismatch_k);
        expect_equal(regex_serial_.counts(&engine, &haystack_strings, &count, sizeof(count), &workspace.overflow,
                                          workspace.data(), workspace.bytes(), nullptr),
                     engine.capability == sz_cap_serial_k ? sz_success_k : sz_device_code_mismatch_k);

        // A workspace of the reported size passes; one a byte short of what the longest haystack
        // needs, null or 8 bytes off the default alignment, and a null overflow word are refused.
        count = 777;
        heap_vector<sz_byte_t> padded = filled_vector(workspace.bytes() + 8, {}, heap_allocator_<sz_byte_t>());
        expect_equal(tier.counts(&engine, &haystack_strings, &count, sizeof(count), &workspace.overflow, padded.data(),
                                 workspace.bytes() - 1, nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(tier.counts(&engine, &haystack_strings, &count, sizeof(count), &workspace.overflow,
                                 padded.data() + 8, workspace.bytes(), nullptr),
                     sz_misaligned_k);
        expect_equal(tier.counts(&engine, &haystack_strings, &count, sizeof(count), &workspace.overflow, nullptr,
                                 workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(tier.counts(&engine, &haystack_strings, &count, sizeof(count), nullptr, workspace.data(),
                                 workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(count, 777);
        expect_equal(tier.counts(&engine, &haystack_strings, &count, sizeof(count), &workspace.overflow,
                                 workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        expect_true(count == 2 && workspace.overflow == 0);
        sz_regex_engine_free(&engine, nullptr);
        expect_equal(heap.live_allocations, 0);
    }
}

/**
 *  @brief A random pattern of literals, classes, anchors, groups and quantifiers, in the syntax
 *      RE2 and `regex-syntax` read alike, over @c check_regex_equivalence_'s haystack characters.
 *
 *  Groups take only unbounded quantifiers, since counted repetitions of groups grow automata
 *  exponentially, which tests their size rather than their meaning.
 */
inline std::string random_regex_(split_mix_generator_t &generator, std::size_t depth) {
    static char const *const atoms[] = {"a",
                                        "b",
                                        "c",
                                        "0",
                                        "_",
                                        " ",
                                        "ab",
                                        "\\n",
                                        ".",
                                        "(?s:.)",
                                        "\\w",
                                        "\\W",
                                        "\\d",
                                        "\\s",
                                        "[a-c]",
                                        "[^a]",
                                        "[ab0_]",
                                        "\xC3\xA9",
                                        "[^a\xC3\xA9]",
                                        "\\x{1F600}",
                                        "[\\x{80}-\\x{10FFFF}]",
                                        "S",
                                        "\xC3\x9F",
                                        "[s\xC3\x9F]",
                                        "\\p{Lu}",
                                        "\\P{Nd}",
                                        "[^\\s\\p{Lt}]",
                                        "(?i:s)"};
    static char const *const quantifiers[] = {"*", "+", "?", "{2}", "{0,2}", "{1,3}", "*?", "+?", "??", "{1,2}?"};
    static char const *const anchors[] = {"^", "$", "\\b", "\\B", "\\A", "\\z", "(?m:^)", "(?m:$)"};
    std::uniform_int_distribution<std::size_t> roll(0, 99);
    std::string pattern;
    for (std::size_t piece = 0, pieces = 1 + roll(generator) % 4; piece != pieces; ++piece) {
        std::size_t const kind = roll(generator);
        if (kind < 10) pattern += anchors[kind % 8];
        else if (kind < 22 && depth < 2)
            pattern += "(" + random_regex_(generator, depth + 1) + ")" + (kind % 2 ? quantifiers[kind % 3] : "");
        else {
            pattern += atoms[kind % 28];
            if (kind % 3 == 0) pattern += quantifiers[kind / 3 % 10];
        }
    }
    if (depth < 2 && roll(generator) < 20) pattern += "|" + random_regex_(generator, depth + 1);
    return pattern;
}

/** Random vocabularies over random haystacks, with stray continuation bytes, truncated codepoints
 *  and folding letters, through @p tier against the serial tier, whose start pass is forced
 *  bit-parallel every other round and whose end walks run the PikeVM every other pair; every third
 *  vocabulary is uncased. Rewrites are compared too where @p rewriting has them. */
inline void check_regex_equivalence_(split_mix_generator_t &generator, regex_tier_t const &tier,
                                     regex_rewriting_t const &rewriting = {}) {
    std::vector<std::string> const characters {
        "a",    "b",    "c", "0",        "_",           "\x20", "\n", "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80",
        "\x80", "\xC3", "S", "\xC3\x9F", "\xE2\x84\xAA"};
    for (std::size_t round = 0; round != scaled_iterations(24); ++round) {
        std::vector<std::string> patterns, haystacks;
        for (std::size_t index = 0; index != 1 + round % 4; ++index) patterns.push_back(random_regex_(generator, 0));
        for (std::size_t index = 0; index != 1 + (round * 5) % 9; ++index)
            haystacks.push_back(random_string(generator, (index * 11 + round * 3) % 200, characters));
        // Haystacks past a batch of windows prime every window's edge
        // and walk their start passes in lockstep.
        if (round % 8 == 7) haystacks.push_back(random_string(generator, 40000 + round * 7919 % 300000, characters));
        std::vector<std::string> forcing;
        if (round % 2) forcing.push_back(regex_past_reverse_budget_k);
        if (round % 4 >= 2) forcing.push_back(regex_past_forward_budget_k);
        check_regex_against_serial_(tier, rewriting, patterns, haystacks, round % 3 == 2 ? sz_uncased_k : sz_cased_k,
                                    forcing);
    }
}

#pragma endregion Regex

#pragma region Subdocuments

/** A tier's engine builder, workspace sizer and the verbs it answers, so each compiled tier meets
 *  the serial one. */
struct subdocuments_tier_t {
    sz_kernel_subdocuments_engine_init_t init;
    sz_kernel_subdocuments_workspace_t workspace;
    sz_kernel_subdocuments_counts_t counts;
    sz_kernel_subdocuments_search_t search;
    sz_kernel_subdocuments_contains_t contains;
};

/** The serial tier, which every other tier is held to. */
inline subdocuments_tier_t const subdocuments_serial_ {sz_subdocuments_engine_init_serial,
                                                       sz_subdocuments_workspace_serial, sz_subdocuments_counts_serial,
                                                       sz_subdocuments_search_serial, sz_subdocuments_contains_serial};

/** The fastest workspace @p sizing reports for @p documents, which walks every one whole, and the
 *  two words every verb writes. */
struct subdocuments_workspace_t {
    heap_vector<sz_byte_t> block {heap_allocator_<sz_byte_t>()};
    sz_workspace_t needed {};
    sz_size_t bytes = 0, malformed_index = STRINGZILLA_SIZE_MAX, overflow = STRINGZILLA_SIZE_MAX;

    subdocuments_workspace_t(sz_kernel_subdocuments_workspace_t sizing, sz_subdocuments_engine_t const *engine,
                             sz_strings_view_t const *documents) {
        expect_equal(sizing(engine, documents->count, strings_bytes_(documents), &needed, nullptr), sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        bytes = needed.device.fastest_bytes;
        expect_equal(block.resize_uninitialized(bytes + 8), status_t::success_k);
    }
    void *data() noexcept { return block.data(); }
};

/** What a tier reports over a batch: its status, the first malformed document, and every match. */
struct subdocuments_found_t {
    sz_status_t status = sz_success_k;
    sz_size_t malformed_index = 0;
    std::vector<sz_match_t> matches;
    std::vector<sz_size_t> offsets;
};

/** Compiles @p paths with @p tier, from @p allocator or from the heap when it is null. */
inline sz_status_t subdocuments_compile_(subdocuments_tier_t const &tier, sz_subdocuments_engine_t *engine,
                                         std::vector<std::string> const &paths, sz_subdocuments_format_t format,
                                         sz_size_t *malformed_index, sz_allocator_t *allocator) {
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const path_strings = strings_over_(paths, views);
    return tier.init(engine, &path_strings, format, sz_subdocuments_options_none_k, malformed_index, allocator,
                     nullptr);
}

/** Every match @p engine reports over @p documents in a workspace of exactly the bytes the tier's
 *  sizing verb reports: a sizing call, then a filling one that must agree with it and with the
 *  counts. Null verdict words, a workspace 8 bytes off the default alignment, and a null or, for at
 *  most one document, one byte short workspace are refused first. A malformed batch of documents
 *  stops after the sizing call. */
inline subdocuments_found_t subdocuments_search_(subdocuments_tier_t const &tier,
                                                 sz_subdocuments_engine_t const *engine,
                                                 std::vector<std::string> const &documents) {
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const document_strings = strings_over_(documents, views);
    subdocuments_workspace_t workspace(tier.workspace, engine, &document_strings);
    subdocuments_found_t found;
    sz_byte_t *const misaligned = workspace.block.data() + 8;
    found.offsets.assign(documents.size() + 1, 0);
    for (auto const &[pointer, bytes] :
         {std::pair<void *, sz_size_t> {workspace.data(),
                                        documents.size() <= 1 ? workspace.needed.device.smallest_bytes - 1 : 0},
          std::pair<void *, sz_size_t> {nullptr, workspace.bytes}})
        expect_equal(tier.search(engine, &document_strings, nullptr, 0, found.offsets.data(), &found.malformed_index,
                                 &workspace.overflow, pointer, bytes, nullptr),
                     sz_unexpected_dimensions_k);
    expect_equal(tier.search(engine, &document_strings, nullptr, 0, found.offsets.data(), &found.malformed_index,
                             &workspace.overflow, misaligned, workspace.bytes, nullptr),
                 sz_misaligned_k);
    expect_equal(tier.search(engine, &document_strings, nullptr, 0, found.offsets.data(), nullptr, &workspace.overflow,
                             workspace.data(), workspace.bytes, nullptr),
                 sz_unexpected_dimensions_k);
    found.status = tier.search(engine, &document_strings, nullptr, 0, found.offsets.data(), &found.malformed_index,
                               &workspace.overflow, workspace.data(), workspace.bytes, nullptr);
    if (found.status != sz_success_k) return found;
    expect_equal(found.malformed_index, documents.size());
    expect_equal(workspace.overflow, 0);

    std::vector<sz_size_t> const sized = found.offsets;
    std::vector<sz_size_t> counts(documents.size(), 0);
    found.matches.resize(sized.back());
    expect_equal(
        tier.search(engine, &document_strings, found.matches.data(), found.matches.size(), found.offsets.data(),
                    &found.malformed_index, &workspace.overflow, workspace.data(), workspace.bytes, nullptr),
        sz_success_k);
    expect_equal(found.offsets, sized);
    expect_equal(tier.counts(engine, &document_strings, counts.data(), sizeof(sz_size_t), &found.malformed_index,
                             &workspace.overflow, workspace.data(), workspace.bytes, nullptr),
                 sz_success_k);
    for (std::size_t index = 0; index != documents.size(); ++index)
        expect_equal(counts[index], sized[index + 1] - sized[index]);
    return found;
}

/** The status of compiling @p paths, freeing the engine again once it compiles; @p malformed_index
 *  names the refused path. */
inline sz_status_t subdocuments_compile_status_(subdocuments_tier_t const &tier, std::vector<std::string> const &paths,
                                                sz_subdocuments_format_t format, sz_size_t &malformed_index) {
    handle_checked_heap_t heap;
    sz_subdocuments_engine_t engine;
    sz_status_t const status = subdocuments_compile_(tier, &engine, paths, format, &malformed_index, &heap.allocator);
    if (status == sz_success_k) sz_subdocuments_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
    return status;
}

/** The status of walking @p documents with @p path alone, where @p malformed_index
 *  names the first malformed one. */
inline sz_status_t subdocuments_walk_status_(subdocuments_tier_t const &tier, std::string const &path,
                                             std::vector<std::string> const &documents, sz_subdocuments_format_t format,
                                             sz_size_t &malformed_index) {
    sz_subdocuments_engine_t engine;
    expect_equal(subdocuments_compile_(tier, &engine, {path}, format, &malformed_index, nullptr), sz_success_k);
    subdocuments_found_t const found = subdocuments_search_(tier, &engine, documents);
    sz_subdocuments_engine_free(&engine, nullptr);
    malformed_index = found.malformed_index;
    return found.status;
}

/** Checks that @p paths select exactly @p expected out of @p document, in document order. */
inline void check_subdocuments_values_(subdocuments_tier_t const &tier, std::string const &document,
                                       std::vector<std::string> const &paths, std::vector<std::string> const &expected,
                                       sz_subdocuments_format_t format = sz_subdocuments_json_k) {
    handle_checked_heap_t heap;
    sz_subdocuments_engine_t engine;
    sz_size_t malformed_index = 0;
    sz_status_t const status = subdocuments_compile_(tier, &engine, paths, format, &malformed_index, &heap.allocator);
    if (!expect_equal(status, sz_success_k)) return;
    subdocuments_found_t const found = subdocuments_search_(tier, &engine, {document});
    expect_equal(found.status, sz_success_k);
    std::vector<std::string> values;
    for (sz_match_t const &match : found.matches)
        values.push_back(document.substr(match.byte_offset, match.byte_length));
    expect_equal(values, expected);
    sz_subdocuments_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** RFC 9535's bookstore and examples, XPath over an XML bookstore, refused paths, and capacities
 *  that cut the matches anywhere. */
inline void check_subdocuments_unit_(subdocuments_tier_t const &tier) {
    sz_subdocuments_format_t const json = sz_subdocuments_json_k, xml = sz_subdocuments_xml_k;
    std::string const bookstore = "{ \"store\": {\n"                                                      //
                                  "    \"book\": [\n"                                                     //
                                  "      { \"category\": \"reference\", \"author\": \"Nigel Rees\", "     //
                                  "\"title\": \"Sayings of the Century\", \"price\": 8.95 },\n"           //
                                  "      { \"category\": \"fiction\", \"author\": \"Evelyn Waugh\", "     //
                                  "\"title\": \"Sword of Honour\", \"price\": 12.99 },\n"                 //
                                  "      { \"category\": \"fiction\", \"author\": \"Herman Melville\", "  //
                                  "\"title\": \"Moby Dick\", \"isbn\": \"0-553-21311-3\",\n"              //
                                  "        \"price\": 8.99 },\n"                                          //
                                  "      { \"category\": \"fiction\", \"author\": \"J. R. R. Tolkien\", " //
                                  "\"title\": \"The Lord of the Rings\",\n"                               //
                                  "        \"isbn\": \"0-395-19395-8\", \"price\": 22.99 }\n"             //
                                  "    ],\n"                                                              //
                                  "    \"bicycle\": { \"color\": \"red\", \"price\": 399 }\n"             //
                                  "  }\n"                                                                 //
                                  "}";
    std::vector<std::string> const authors {R"("Nigel Rees")", R"("Evelyn Waugh")", R"("Herman Melville")",
                                            R"("J. R. R. Tolkien")"};
    check_subdocuments_values_(tier, bookstore, {"$.store.book[*].author"}, authors);
    check_subdocuments_values_(tier, bookstore, {"$..author"}, authors);
    // A one-byte `\u` escape in a key or a name selector stands for its rune, not the letter `u`.
    check_subdocuments_values_(tier, R"({"ab": 1, "au": 2})", {"$.ab", "$['\\u0061u']"}, {"1", "2"});
    check_subdocuments_values_(tier, bookstore, {"$.store..price"}, {"8.95", "12.99", "8.99", "22.99", "399"});
    check_subdocuments_values_(tier, bookstore, {"$..book[1::2]['title']"},
                               {R"("Sword of Honour")", R"("The Lord of the Rings")"});
    check_subdocuments_values_(tier, bookstore, {"$"}, {bookstore});
    check_subdocuments_values_(tier, bookstore, {"$..book[4]", "$.missing", "$..price.x", "$..book[::0]"}, {});
    check_subdocuments_values_(tier, bookstore, {"$ .store [ 'bicycle' ] [\"color\"]"}, {R"("red")"});

    // Paths selecting one node report it once each, by path, after the container holding it.
    check_subdocuments_values_(
        tier, bookstore, {"$..bicycle.price", "$.store.bicycle", "$..price", "$.*.bicycle..price"},
        {"8.95", "12.99", "8.99", "22.99", R"({ "color": "red", "price": 399 })", "399", "399", "399"});
    check_subdocuments_values_(tier, R"({"a":{"a":{"b":1}}})", {"$..a..b", "$..b", "$..a"},
                               {R"({"a":{"b":1}})", R"({"b":1})", "1", "1"});
    check_subdocuments_values_(tier, R"([[0, 1], [2, [3, 4]], 5])", {"$..[1]", "$[*][*]"},
                               {"0", "1", "1", "[2, [3, 4]]", "2", "[3, 4]", "[3, 4]", "4"});
    check_subdocuments_values_(tier, R"( [ -1.5e+3 , true , false , null , "" ] )", {"$[0:5:2]", "$[3:]"},
                               {"-1.5e+3", "false", "null", R"("")", R"("")"});

    // Negative indices, backward slices and unions, still reported in document order,
    // each node once per path.
    check_subdocuments_values_(tier, bookstore, {"$..book[-1].title", "$..book[0,1].title"},
                               {R"("Sayings of the Century")", R"("Sword of Honour")", R"("The Lord of the Rings")"});
    check_subdocuments_values_(tier, bookstore, {"$..book[-2:].author", "$.store.book[-5]", "$..book[-4].price"},
                               {"8.95", R"("Herman Melville")", R"("J. R. R. Tolkien")"});
    check_subdocuments_values_(tier, bookstore, {"$..book[::-1].price", "$..book[3:0:-2].price"},
                               {"8.95", "12.99", "12.99", "8.99", "22.99", "22.99"});
    std::string const letters = R"(["a","b","c","d","e","f","g"])";
    check_subdocuments_values_(tier, letters, {"$[5:1:-2]"}, {R"("d")", R"("f")"});
    check_subdocuments_values_(tier, letters, {"$[0:2, 5]", "$[0, 0]"}, {R"("a")", R"("a")", R"("b")", R"("f")"});
    check_subdocuments_values_(tier, letters, {"$[-1:-3:-1]", "$[:-5]", "$[-3:-1]"},
                               {R"("a")", R"("b")", R"("e")", R"("f")", R"("f")", R"("g")"});
    // Pending runs nest, and a run's array is reported before what the run settles.
    check_subdocuments_values_(tier, "[[1,2,3],[4,5]]", {"$..[-1]", "$[-1][-1]"}, {"3", "[4,5]", "5", "5"});
    check_subdocuments_values_(tier, R"([{"a":1},{"a":2,"b":[3,{"a":4}]}])", {"$[-1]..a"}, {"2", "4"});

    // Filters: existence, comparisons, the functions, nesting, and filters inside pending runs.
    check_subdocuments_values_(
        tier, bookstore, {"$..book[?@.isbn].title", "$..book[?!@.isbn].author"},
        {R"("Nigel Rees")", R"("Evelyn Waugh")", R"("Moby Dick")", R"("The Lord of the Rings")"});
    check_subdocuments_values_(
        tier, bookstore, {"$..book[?@.price<10].title", "$..book[?@.price < 10 && @.category == 'fiction'].title"},
        {R"("Sayings of the Century")", R"("Moby Dick")", R"("Moby Dick")"});
    check_subdocuments_values_(tier, bookstore,
                               {"$..book[?length(@.title) > 15].title", "$.store[?count(@.*) == 2].color"},
                               {R"("Sayings of the Century")", R"("The Lord of the Rings")", R"("red")"});
    check_subdocuments_values_(tier, bookstore, {"$.store.book[?value(@..price) > 20].title"},
                               {R"("The Lord of the Rings")"});
    check_subdocuments_values_(
        tier, bookstore, {"$..book[?match(@.author, '.*Tolkien')].price", "$..book[?search(@.title, 'of')].price"},
        {"8.95", "12.99", "22.99", "22.99"});
    std::string const filtered =
        R"({"a": [3, 5, 1, 2, 4, 6, {"b": "j"}, {"b": "k"}, {"b": {}}, {"b": "kilo"}], )" R"("o": {"p": 1, "q": 2, "r": 3, "s": 5, "t": {"u": 6}}, "e": "f"})";
    check_subdocuments_values_(tier, filtered, {"$.a[?@.b == 'kilo']", "$.a[?(@.b == 'kilo')]"},
                               {R"({"b": "kilo"})", R"({"b": "kilo"})"});
    check_subdocuments_values_(tier, filtered, {"$.a[?@>3.5]", "$.a[?@<2 || @.b == \"k\"]"},
                               {"5", "1", "4", "6", R"({"b": "k"})"});
    check_subdocuments_values_(tier, filtered, {"$.o[?@<3, ?@<3]", "$.o[?@>1 && @<4]", "$.o[?@.u || @.x]"},
                               {"1", "2", "2", "3", R"({"u": 6})"});
    check_subdocuments_values_(
        tier, filtered, {"$.a[?match(@.b, \"[jk]\")]", "$.a[?search(@.b, \"[jk]\")]"},
        {R"({"b": "j"})", R"({"b": "j"})", R"({"b": "k"})", R"({"b": "k"})", R"({"b": "kilo"})"});
    // I-Regexp's `.` skips line breaks, and its `^` and `$` are plain characters.
    check_subdocuments_values_(tier, R"(["a\nb", "axb", "^a$", "a"])",
                               {"$[?match(@, 'a.b')]", "$[?search(@, '^a')]", "$[?match(@, 'a')]"},
                               {R"("axb")", R"("^a$")", R"("a")"});
    check_subdocuments_values_(tier, R"([{"x": [1, 5]}, {"x": [2]}, {"y": 9}])",
                               {"$[?@.x[?@ > 4]]", "$[?@.y, 0]", "$[-1][?@ == 9]"},
                               {R"({"x": [1, 5]})", R"({"x": [1, 5]})", R"({"y": 9})", "9"});
    check_subdocuments_values_(tier, R"({"a": {"a": {"b": 1}}, "b": 2})",
                               {"$..[?@.b]", "$..[?@ == 1]", "$..[?length(@) == 1]"},
                               {R"({"a": {"b": 1}})", R"({"b": 1})", R"({"b": 1})", "1"});

    // Keys match after unescaping either side, and duplicate keys are all reported, as written.
    std::string const escaped = "{\"a\\\"b\":1,\"A\":2,\"caf\xC3\xA9\":3,\"\\ud83d\\ude00\":4," //
                                "\"a\\\\b\":5,\"x\\/y\":6,\"caf\\u00e9\":7}";
    check_subdocuments_values_(tier, escaped, {R"($['a"b'])", R"($["a\"b"])", "$.A"}, {"1", "1", "2"});
    check_subdocuments_values_(tier, escaped, {"$['caf\xC3\xA9']", R"($['caf\u00e9'])"}, {"3", "3", "7", "7"});
    check_subdocuments_values_(tier, escaped, {"$['\xF0\x9F\x98\x80']", R"($['a\\b'])", "$['x/y']"}, {"4", "5", "6"});

    std::string const bookstore_markup = R"(<?xml version="1.0"?>
<!-- the catalog -->
<store xmlns:b="urn:books">
  <book category="reference" b:id="1"><author>Nigel Rees</author><title lang="en">Sayings</title><price>8.95</price></book>
  <book category="fiction"><author>Evelyn Waugh</author><title lang='en'>Sword</title><price>12.99</price></book>
  <b:book category="fiction"><author>Herman &amp; Melville</author><title>Moby Dick</title></b:book>
  <bicycle color="red"><price>399</price></bicycle>
</store>)";
    check_subdocuments_values_(tier, bookstore_markup, {"/store/book/author"},
                               {"<author>Nigel Rees</author>", "<author>Evelyn Waugh</author>"}, xml);
    check_subdocuments_values_(tier, bookstore_markup, {"//author/text()"},
                               {"Nigel Rees", "Evelyn Waugh", "Herman &amp; Melville"}, xml);
    check_subdocuments_values_(tier, bookstore_markup, {"/store/book[2]/title/@lang", "//@category"},
                               {"reference", "fiction", "en", "fiction"}, xml);
    // QName prefixes stay as written, positions count the siblings passing the step's test, and a
    // namespace declaration is no attribute.
    check_subdocuments_values_(tier, bookstore_markup,
                               {"/store/*[3]/title/text()", "//b:book/author/text()", "//@b:id", "/store/@*"},
                               {"1", "Herman &amp; Melville", "Moby Dick"}, xml);
    check_subdocuments_values_(tier, bookstore_markup, {"//book[1]/price/text()", "//price/text()"},
                               {"8.95", "8.95", "12.99", "399"}, xml);
    check_subdocuments_values_(tier, bookstore_markup, {"/store/bicycle"},
                               {R"(<bicycle color="red"><price>399</price></bicycle>)"}, xml);
    check_subdocuments_values_(tier, bookstore_markup, {"/store/text()[5]", "/store/text()[6]"}, {"\n"}, xml);
    // A text node is any character data and CDATA between other markup, so comments and processing
    // instructions split one, and an empty CDATA section is one.
    std::string const mixed = "<a>x<![CDATA[y<]]>z<!--c-->w<?pi d?>v<b/>u<c><![CDATA[]]></c></a>";
    check_subdocuments_values_(tier, mixed, {"/a/text()", "/a/text()[2]"}, {"x<![CDATA[y<]]>z", "w", "w", "v", "u"},
                               xml);
    check_subdocuments_values_(tier, mixed, {"/a/b", "//c/text()"}, {"<b/>", "<![CDATA[]]>"}, xml);
    check_subdocuments_values_(tier, "<a k='x>\"y' j = \"1\" ></a >", {"/a/@k", "/a/@*"}, {"x>\"y", "x>\"y", "1"}, xml);
    std::string const nested = "<r><a>1</a><b><a>2</a><a>3</a></b><a>4</a></r>";
    check_subdocuments_values_(tier, nested, {"//a[1]"}, {"<a>1</a>", "<a>2</a>"}, xml);
    check_subdocuments_values_(tier, nested, {"//a[2]", "/r/a[2]/text()", "//a[0]"}, {"<a>3</a>", "<a>4</a>", "4"},
                               xml);
    check_subdocuments_values_(tier, "<a><a><a/></a></a>", {"//a//a", "/a"},
                               {"<a><a><a/></a></a>", "<a><a/></a>", "<a/>"}, xml);

    // Refused paths are named by their index among accepted ones.
    sz_size_t malformed_index = 0;
    for (char const *path : {"$[0,]", "$[?@.a == @.b]", "$[?$.a]", "$[?count(@.a)]", "$..", "$[01]", "$ ", "$[- 1]",
                             R"($["\x"])", R"($['\ud800'])", "", "$[9007199254740992]", "$[1:2:-0]", "$..[-0]",
                             "$[?((((((((((((((((((((((((((((((((@.a))))))))))))))))))))))))))))))))]"}) {
        expect_equal(subdocuments_compile_status_(tier, {"$.fine", "$[0]", path, "$.too"}, json, malformed_index),
                     sz_invalid_syntax_k);
        expect_equal(malformed_index, 2);
    }
    for (char const *path : {"$", "/", "//", "/a/", "/a[-1]", "/a[x]", "/a/..", "/child::a", "/a[1][2]", "/a|/b"}) {
        expect_equal(subdocuments_compile_status_(tier, {"/fine", path}, xml, malformed_index), sz_invalid_syntax_k);
        expect_equal(malformed_index, 1);
    }
    for (char const *path :
         {"$[9007199254740991]", "$ .a", "$[::]", "$..[*]", "$['']", "$[-1]", "$[ 0 , 'a' , * , 1:2: , -2 ]",
          "$[?@.a, ?@.b]", "$..[?@.x[?@.y > -1.5e+3]]", "$[?@ == true || @ == null || @ != \"x\"]"})
        expect_equal(subdocuments_compile_status_(tier, {path}, json, malformed_index), sz_success_k);
    for (char const *path : {"/a/text", "/p:a//q:b[3]", "//\xC3\xA9", "/a-b.c_d", "/a[0]"})
        expect_equal(subdocuments_compile_status_(tier, {path}, xml, malformed_index), sz_success_k);

    // A capacity cuts the matches anywhere, leaving offsets true and the array past it untouched.
    auto const check_capacities = [&](std::vector<std::string> const &documents, std::vector<std::string> const &paths,
                                      sz_subdocuments_format_t format) {
        std::vector<sz_string_view_t> views;
        sz_strings_view_t const document_strings = strings_over_(documents, views);
        sz_subdocuments_engine_t engine;
        expect_equal(subdocuments_compile_(tier, &engine, paths, format, &malformed_index, nullptr), sz_success_k);
        subdocuments_found_t const full = subdocuments_search_(tier, &engine, documents);
        subdocuments_workspace_t workspace(tier.workspace, &engine, &document_strings);
        sz_size_t const total = full.offsets.back();
        for (sz_size_t capacity : {sz_size_t(1), sz_size_t(63), sz_size_t(65), total - 1, total}) {
            sz_match_t const sentinel {111, 222, 333, 444};
            std::vector<sz_match_t> matches(capacity + 1, sentinel);
            std::vector<sz_size_t> offsets(documents.size() + 1, 999);
            expect_equal(tier.search(&engine, &document_strings, matches.data(), capacity, offsets.data(),
                                     &workspace.malformed_index, &workspace.overflow, workspace.data(), workspace.bytes,
                                     nullptr),
                         sz_success_k);
            expect_equal(offsets, full.offsets);
            expect_equal(std::memcmp(matches.data(), full.matches.data(), capacity * sizeof(sz_match_t)), 0);
            expect_equal(std::memcmp(&matches[capacity], &sentinel, sizeof(sz_match_t)), 0);
        }
        // A strided count leaves the entries between its own alone.
        std::vector<sz_size_t> counts(documents.size() * 2, 7);
        expect_equal(
            tier.counts(&engine, &document_strings, counts.data(), 2 * sizeof(sz_size_t), &workspace.malformed_index,
                        &workspace.overflow, workspace.data(), workspace.bytes, nullptr),
            sz_success_k);
        for (std::size_t index = 0; index != documents.size(); ++index) {
            expect_equal(counts[index * 2], full.offsets[index + 1] - full.offsets[index]);
            expect_equal(counts[index * 2 + 1], 7);
        }
        sz_subdocuments_engine_free(&engine, nullptr);
    };
    std::vector<std::string> json_documents(5, bookstore);
    json_documents.push_back(R"([[[[1]]], {"x": [true, null]}])");
    check_capacities(json_documents, {"$..*", "$..price", "$", "$..[-1]", "$..[?@.price > 10]"}, json);
    check_capacities(std::vector<std::string>(5, bookstore_markup), {"//*", "//@*", "//text()", "/store/book[2]"}, xml);
}

/** Malformed documents fail with their index, as does every truncation of one spanning several
 *  blocks, refused allocations return everything taken before them, and a hundred thousand levels
 *  of nesting walk like one. */
inline void check_subdocuments_safety_(subdocuments_tier_t const &tier) {
    sz_subdocuments_format_t const json = sz_subdocuments_json_k, xml = sz_subdocuments_xml_k;
    sz_size_t malformed_index = 0;

    // Unbalanced, unterminated and misplaced structure, behind a valid document,
    // so the index is not the first.
    for (char const *document :
         {R"({"a":1)", "{\"a\":\"b}", "[1,2]]", R"({"a" 1})", R"({"a":1,})", "[1 2]", R"({"a":tru})", R"({"a":01})",
          R"({"a":1}x)", "", "[}", R"(["\"])", "[1.]", R"({"a":1}{})"})
        for (char const *path : {"$..*", "$..[-1]", "$..[?@]"}) {
            expect_equal(subdocuments_walk_status_(tier, path, {"[0]", document}, json, malformed_index),
                         sz_invalid_syntax_k);
            expect_equal(malformed_index, 1);
        }
    for (char const *document :
         {"<a>", "<a></b>", "<a>x</a></a>", "<a b=\"x>", "<a><!-- x</a>", "<a><![CDATA[x</a>", "<a><?pi</a>",
          "<a/><b/>", "text<a/>", "", "<a x=1/>", "<a><b></a></b>", "<!DOCTYPE a [<!ENTITY e \"x\">]><a/>"})
        for (char const *path : {"//*", "//@*", "//text()", "/z"}) {
            expect_equal(subdocuments_walk_status_(tier, path, {"<a/>", document}, xml, malformed_index),
                         sz_invalid_syntax_k);
            expect_equal(malformed_index, 1);
        }

    // What no path enters is skipped by its nesting alone, so it goes unvalidated.
    expect_equal(subdocuments_walk_status_(tier, "$.b", {R"({"a":{"x":tru},"b":1})"}, json, malformed_index),
                 sz_success_k);
    expect_equal(subdocuments_walk_status_(tier, "$..*", {R"({"a":{"x":tru},"b":1})"}, json, malformed_index),
                 sz_invalid_syntax_k);
    expect_equal(subdocuments_walk_status_(tier, "/a/z", {"<a><b><c></d></b></a>"}, xml, malformed_index),
                 sz_success_k);
    expect_equal(subdocuments_walk_status_(tier, "//*", {"<a><b><c></d></b></a>"}, xml, malformed_index),
                 sz_invalid_syntax_k);

    // But a `/` outside strings, which starts every comment, fails a JSON document wherever it
    // lies: in the block a skip starts in, a block it skims whole, the block it ends in, or the
    // walked part, while slashes in strings pass.
    for (char const *document :
         {R"({"a":{"x":1 /* } */},"b":1})", "{\"a\":[1, // ]\n 2],\"b\":1}", R"({"a":{"x":"/"} /**/,"b":1})",
          "// c\n{\"b\":1}", R"({"b":1} //)", R"({"a":[\/],"b":1})", R"({"b":1/2})"})
        for (char const *path : {"$.b", "$..*", "$..[-1]"}) {
            expect_equal(subdocuments_walk_status_(tier, path, {"[0]", document}, json, malformed_index),
                         sz_invalid_syntax_k);
            expect_equal(malformed_index, 1);
        }
    for (std::size_t offset = 0; offset != 200; ++offset) {
        std::string const before(offset, 'f'), after(200 - offset, 'f');
        std::string const strict = "{\"a\":[\"" + before + "\",\"/\",\"" + after + "\"],\"b\":1}";
        std::string const commented = "{\"a\":[\"" + before + "\",/**/\"" + after + "\"],\"b\":1}";
        expect_equal(subdocuments_walk_status_(tier, "$.b", {strict}, json, malformed_index), sz_success_k);
        expect_equal(subdocuments_walk_status_(tier, "$.b", {"[0]", commented}, json, malformed_index),
                     sz_invalid_syntax_k);
        expect_equal(malformed_index, 1);
    }

    // Every proper prefix of a document spanning several blocks is malformed, walked or skipped.
    std::string const json_document =
        "{\"store\": {\"book\": [{\"title\": \"Sayings \\\"of\\\" the [Century]\", \"price\": 8.95, "        //
        "\"tags\": [\"a,b\", \"c:d\", {}]}, {\"title\": \"Sword\\\\\", \"price\": 12.99, \"isbn\": null}], " //
        "\"bicycle\": {\"color\": \"red\", \"price\": 399, \"gears\": [1, -2.5e+3, true, false]}}}";
    std::string const xml_document =
        R"(<?xml version="1.0"?><!-- c --><store xmlns:b="u"><book id='1' b:k="x>y">)" R"(<title>A &amp; B</title><![CDATA[<x>]]><?pi d?></book><b:book/>)" R"(<price>8.95</price></store>)";
    for (std::size_t length = 0; length != json_document.size(); ++length)
        for (char const *path : {"$..*", "$.x", "$..[-1]", "$..[?@.price > 1]"}) {
            expect_equal(subdocuments_walk_status_(tier, path, {json_document, json_document.substr(0, length)}, json,
                                                   malformed_index),
                         sz_invalid_syntax_k);
            expect_equal(malformed_index, 1);
        }
    for (std::size_t length = 0; length != xml_document.size(); ++length)
        for (char const *path : {"//*", "/z", "//text()"}) {
            expect_equal(subdocuments_walk_status_(tier, path, {xml_document, xml_document.substr(0, length)}, xml,
                                                   malformed_index),
                         sz_invalid_syntax_k);
            expect_equal(malformed_index, 1);
        }

    // An empty vocabulary compiles nothing; a zero stride cannot address one count per document.
    expect_equal(subdocuments_compile_status_(tier, {}, json, malformed_index), sz_unexpected_dimensions_k);
    {
        std::vector<std::string> const documents {"1"};
        std::vector<sz_string_view_t> views;
        sz_strings_view_t const document_strings = strings_over_(documents, views);
        sz_subdocuments_engine_t engine;
        sz_size_t count = 7;
        expect_equal(subdocuments_compile_(tier, &engine, {"$"}, json, &malformed_index, nullptr), sz_success_k);
        subdocuments_workspace_t workspace(tier.workspace, &engine, &document_strings);
        expect_equal(tier.counts(&engine, &document_strings, &count, 0, &workspace.malformed_index, &workspace.overflow,
                                 workspace.data(), workspace.bytes, nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(count, 7);
        sz_subdocuments_engine_free(&engine, nullptr);
    }

    // Every allocation refused in turn, the regex engine's too, returns all before it.
    auto const check_refusals = [&](std::vector<std::string> const &paths, std::vector<std::string> const &documents,
                                    sz_subdocuments_format_t format) {
        for (std::size_t growths = 0;; ++growths) {
            if (!expect_true(growths != 64, "A walk must succeed once the allocator grants it enough")) break;
            size_checked_heap_t heap;
            heap.growths_left = growths;
            sz_subdocuments_engine_t engine;
            sz_status_t status = subdocuments_compile_(tier, &engine, paths, format, &malformed_index, &heap.allocator);
            if (status == sz_success_k) {
                status = subdocuments_search_(tier, &engine, documents).status;
                sz_subdocuments_engine_free(&engine, nullptr);
            }
            expect_true(heap.blocks.empty());
            expect_equal(heap.mismatches, 0);
            if (status == sz_success_k || !expect_equal(status, sz_bad_alloc_k)) break;
        }
    };
    std::vector<std::string> json_paths {"$..a", "$['c']..d", "$..[-1]", "$..[?@.a > 0]", "$..[?search(@, 'x')]"};
    check_refusals(json_paths, {std::string(1000, '[') + std::string(1000, ']'), R"({"a":"x"})"}, json);
    std::string deep_markup;
    for (std::size_t level = 0; level != 1000; ++level) deep_markup += "<a>";
    for (std::size_t level = 0; level != 1000; ++level) deep_markup += "</a>";
    check_refusals({"//a", "/a/b[2]", "//@x"}, {deep_markup, R"(<a x="1"/>)"}, xml);

    // The depth stack lives in the workspace rather than in recursion,
    // so a hundred thousand levels walk like one.
    std::size_t const levels = 100000;
    sz_subdocuments_engine_t engine;
    expect_equal(subdocuments_compile_(tier, &engine, {"$..*", "$[0][0][0][0][0]..[0]", "$..[-1]", "$..[?@]"}, json,
                                       &malformed_index, nullptr),
                 sz_success_k);
    subdocuments_found_t const nested = subdocuments_search_(
        tier, &engine, {std::string(levels, '[') + "7" + std::string(levels, ']')});
    expect_equal(nested.status, sz_success_k);
    expect_equal(nested.offsets.back(), levels + (levels - 5) + levels + levels);
    sz_subdocuments_engine_free(&engine, nullptr);
    for (char const *path : {"$..*", "$.x"})
        expect_equal(subdocuments_walk_status_(tier, path, {std::string(levels, '[') + std::string(levels - 1, ']')},
                                               json, malformed_index),
                     sz_invalid_syntax_k);
    deep_markup.clear();
    for (std::size_t level = 0; level != levels; ++level) deep_markup += "<a>";
    for (std::size_t level = 0; level != levels; ++level) deep_markup += "</a>";
    expect_equal(subdocuments_compile_(tier, &engine, {"//a", "/a/a/a//a[1]", "/z"}, xml, &malformed_index, nullptr),
                 sz_success_k);
    subdocuments_found_t const nested_markup = subdocuments_search_(tier, &engine, {deep_markup});
    expect_equal(nested_markup.status, sz_success_k);
    expect_equal(nested_markup.offsets.back(), levels + (levels - 3));
    sz_subdocuments_engine_free(&engine, nullptr);

    // The smallest workspace walks the shallow document alike and skips both deep ones under a
    // filter, a frame per structural byte, counting them as the device tiers do.
    std::string const deep = std::string(40, '[') + "1" + std::string(40, ']');
    std::vector<std::string> const shallow_and_deep {deep, "[[1]]", deep};
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const document_strings = strings_over_(shallow_and_deep, views);
    expect_equal(subdocuments_compile_(tier, &engine, {"$..[?@ == 1]"}, json, &malformed_index, nullptr), sz_success_k);
    subdocuments_workspace_t workspace(tier.workspace, &engine, &document_strings);
    subdocuments_found_t const whole = subdocuments_search_(tier, &engine, shallow_and_deep);
    std::vector<sz_size_t> counts(shallow_and_deep.size(), STRINGZILLA_SIZE_MAX);
    expect_equal(tier.counts(&engine, &document_strings, counts.data(), sizeof(sz_size_t), &workspace.malformed_index,
                             &workspace.overflow, workspace.data(), workspace.needed.device.smallest_bytes, nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 2);
    expect_equal(workspace.malformed_index, shallow_and_deep.size());
    expect_equal(counts[1], whole.offsets[2] - whole.offsets[1]);
    std::vector<sz_size_t> offsets(shallow_and_deep.size() + 1, STRINGZILLA_SIZE_MAX);
    std::vector<sz_match_t> matches(whole.matches.size());
    expect_equal(tier.search(&engine, &document_strings, matches.data(), matches.size(), offsets.data(),
                             &workspace.malformed_index, &workspace.overflow, workspace.data(),
                             workspace.needed.device.smallest_bytes, nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 2);
    expect_equal(offsets[1], 0);
    expect_equal(offsets[2] - offsets[1], counts[1]);
    expect_equal(offsets[3], offsets[2]);
    for (sz_size_t index = 0; index != counts[1]; ++index)
        expect_equal(matches[index].byte_offset, whole.matches[whole.offsets[1] + index].byte_offset);
    sz_u1x8_t contained = 0xFF;
    expect_equal(tier.contains(&engine, &document_strings, &contained, &workspace.malformed_index, &workspace.overflow,
                               workspace.data(), workspace.needed.device.smallest_bytes, nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 2);
    expect_equal(contained & 7u, 2u);
    sz_subdocuments_engine_free(&engine, nullptr);

    // A negative index keeps a slot per pending element, past what the path's one step seats.
    std::vector<std::string> const flat {"[1,2,3,4]"};
    sz_strings_view_t const flat_strings = strings_over_(flat, views);
    expect_equal(subdocuments_compile_(tier, &engine, {"$[-1]"}, json, &malformed_index, nullptr), sz_success_k);
    subdocuments_workspace_t flat_workspace(tier.workspace, &engine, &flat_strings);
    expect_equal(tier.counts(&engine, &flat_strings, counts.data(), sizeof(sz_size_t), &flat_workspace.malformed_index,
                             &flat_workspace.overflow, flat_workspace.data(),
                             flat_workspace.needed.device.smallest_bytes, nullptr),
                 sz_success_k);
    expect_equal(flat_workspace.overflow, 1);
    expect_equal(counts[0], 0);
    sz_subdocuments_engine_free(&engine, nullptr);
}

/** A random JSON value at most @p depth containers deep, over a few keys, one of them spelled with
 *  an escape, so random paths reach into it, and strings holding brackets, escapes and runs long
 *  enough to cross a block. */
inline void random_json_(split_mix_generator_t &generator, std::size_t depth, std::string &json) {
    static char const *const keys[] = {"a", "b", "name", "n\\u0061me", "x\\\"y"};
    static char const *const scalars[] = {"0", "-1.5e+3", "7", "true", "false", "null"};
    static char const *const pieces[] = {"a", "{", "]", ":", ",", "\x20", "\\\"", "\\\\", "\\n", "\xC3\xA9"};
    static char const *const blanks[] = {"", "", "\x20", "\n\t"};
    std::size_t const kind = generator() % (depth ? 10 : 6);
    if (kind < 3) json += scalars[generator() % std::size(scalars)];
    else if (kind < 6) {
        json += '"';
        for (std::size_t count = generator() % 48; count; --count) json += pieces[generator() % std::size(pieces)];
        json += '"';
    }
    else {
        bool const object = kind < 8;
        json += object ? '{' : '[';
        for (std::size_t index = 0, count = generator() % 5; index != count; ++index) {
            json += index ? "," : "";
            json += blanks[generator() % std::size(blanks)];
            if (object)
                json += std::string("\"") + keys[generator() % std::size(keys)] + "\"" +
                        blanks[generator() % std::size(blanks)] + ":";
            json += blanks[generator() % std::size(blanks)];
            random_json_(generator, depth - 1, json);
        }
        json += blanks[generator() % std::size(blanks)];
        json += object ? '}' : ']';
    }
}

/** A random XML element at most @p depth levels deep, with prefixed names, both quotes, entities,
 *  and CDATA, comments and processing instructions mixed into its content. */
inline void random_xml_(split_mix_generator_t &generator, std::size_t depth, std::string &xml) {
    static char const *const names[] = {"a", "b", "p:a"};
    static char const *const attributes[] = {" k=\"1\"", " p:k='x>\"y'", " j = \"&amp;\"", " xmlns:p=\"u\""};
    static char const *const contents[] = {"x", " &lt;y ", "<![CDATA[<a>]]>", "<!-- <a> -->", "<?pi d?>", "\n  "};
    std::string const name = names[generator() % std::size(names)];
    xml += "<" + name;
    for (char const *attribute : attributes) xml += generator() % 3 ? "" : attribute;
    if (!depth || generator() % 4 == 0) {
        xml += "/>";
        return;
    }
    xml += ">";
    for (std::size_t count = generator() % 5; count; --count)
        if (generator() % 2) random_xml_(generator, depth - 1, xml);
        else xml += contents[generator() % std::size(contents)];
    xml += "</" + name + ">";
}

/** Random paths over random JSON and XML documents, every tier reporting exactly
 *  what the serial one reports. */
inline void check_subdocuments_equivalence_(split_mix_generator_t &generator, subdocuments_tier_t const &tier) {
    static char const *const segments[] = {".a",
                                           ".b",
                                           "..a",
                                           ".name",
                                           ".*",
                                           "[0]",
                                           "[-1]",
                                           "[1:]",
                                           "..*",
                                           "[::-1]",
                                           "['a',0]",
                                           "..name",
                                           "..[1]",
                                           "[?@.a]",
                                           "[?@ > 0]",
                                           "[?@.name == 'a']",
                                           "[?length(@) > 1]"};
    static char const *const steps[] = {"/a", "/b", "//a", "//p:a", "/*", "//*", "/a[1]", "//*[2]"};
    static char const *const ends[] = {"", "", "/text()", "//text()", "/@k", "//@*", "/@p:k"};
    subdocuments_tier_t const &serial = subdocuments_serial_;

    auto const check_batch = [&](std::vector<std::string> const &paths, std::vector<std::string> const &documents,
                                 sz_subdocuments_format_t format) {
        sz_subdocuments_engine_t expected_engine, engine;
        sz_size_t malformed_index = 0;
        expect_equal(subdocuments_compile_(serial, &expected_engine, paths, format, &malformed_index, nullptr),
                     sz_success_k);
        expect_equal(subdocuments_compile_(tier, &engine, paths, format, &malformed_index, nullptr), sz_success_k);
        subdocuments_found_t const expected = subdocuments_search_(serial, &expected_engine, documents);
        subdocuments_found_t const found = subdocuments_search_(tier, &engine, documents);
        expect_equal(expected.status, sz_success_k);
        expect_equal(found.status, sz_success_k);
        expect_equal(found.offsets, expected.offsets);
        expect_true(found.matches.empty() || std::memcmp(found.matches.data(), expected.matches.data(),
                                                         found.matches.size() * sizeof(sz_match_t)) == 0);
        sz_subdocuments_engine_free(&expected_engine, nullptr);
        sz_subdocuments_engine_free(&engine, nullptr);
    };

    for (std::size_t round = 0; round != scaled_iterations(24); ++round) {
        bool const markup = round % 3 == 2;
        std::vector<std::string> paths, documents;
        for (std::size_t index = 0; index != 1 + round % 8; ++index) {
            std::string path = markup ? "" : "$";
            for (std::size_t count = 1 + generator() % 3; count; --count)
                path += markup ? steps[generator() % std::size(steps)] : segments[generator() % std::size(segments)];
            paths.push_back(markup ? path + ends[generator() % std::size(ends)] : path);
        }
        for (std::size_t index = 0; index != 2 + round % 5; ++index) {
            documents.emplace_back();
            if (markup) random_xml_(generator, 2 + round % 3, documents.back());
            else random_json_(generator, 2 + round % 3, documents.back());
        }
        check_batch(paths, documents, markup ? sz_subdocuments_xml_k : sz_subdocuments_json_k);
    }

    // Hundreds of values side by side, so pending runs, skips and text runs cross many blocks.
    for (std::size_t round = 0; round != scaled_iterations(4); ++round) {
        std::vector<std::string> documents(3, "["), markup {"<r>"};
        for (std::string &document : documents) {
            for (std::size_t index = 0; index != 200 + round * 50; ++index) {
                document += index ? ", " : "";
                random_json_(generator, 3, document);
            }
            document += "]";
        }
        for (std::size_t index = 0; index != 200 + round * 50; ++index) random_xml_(generator, 3, markup.back());
        markup.back() += "</r>";
        check_batch({"$[*]", "$..name", "$[-1]..*", "$[?@.a]", "$[100:][::-1].b"}, documents, sz_subdocuments_json_k);
        check_batch({"/r/*", "//p:a/@*", "//text()", "/r/a[3]//b"}, markup, sz_subdocuments_xml_k);
    }
}

#pragma endregion Subdocuments

#pragma region UTF8 Runes

/** Repeats one UTF-8 encoded codepoint @p repeats times, giving a run of a single byte-width. */
inline std::string uniform_utf8_run_(char const *encoded_rune, std::size_t repeats) {
    std::string text;
    text.reserve(std::strlen(encoded_rune) * repeats);
    for (std::size_t repeat = 0; repeat != repeats; ++repeat) text += encoded_rune;
    return text;
}

/**
 *  @brief Streams @c unpack over the entire @p text, collecting every decoded rune.
 *
 *  Mirrors the documented streaming contract: each call decodes a prefix of the remaining bytes and
 *  reports how many runes it produced and how many bytes it consumed; every call must advance, so
 *  the loop terminates.
 *
 *  A small @p chunk_capacity forces the capacity-limited resume path, where the decoder fills the
 *  buffer, returns mid-input, and resumes after the consumed bytes.
 */
inline void collect_unpacked_runes_(sz_kernel_utf8_decode_t unpack, sz_cptr_t text, sz_size_t length,
                                    sz_size_t chunk_capacity, std::vector<sz_rune_t> &out) {
    out.clear();
    expect_true(chunk_capacity <= 64u); // The stack buffer below
    sz_size_t offset = 0;
    while (offset < length) {
        sz_rune_t chunk_runes[64];
        sz_size_t chunk_count = 0;
        sz_size_t const consumed = kernel_result<sz_size_t>(unpack, text + offset, length - offset, chunk_runes,
                                                            chunk_capacity, &chunk_count);
        expect_true(consumed > 0); // Must advance, otherwise the streaming loop would never terminate
        offset += consumed;
        // Fill-or-drain: a call that stops short of the end must have filled the capacity, so an
        // iterator decodes once per buffer whatever the script width, never once per register.
        expect_true((offset == length || chunk_count == chunk_capacity), "Unpack stopped before filling capacity");
        for (sz_size_t index = 0; index != chunk_count; ++index) out.push_back(chunk_runes[index]);
    }
}

/** One backend's UTF-8 codepoint kernels: a capability's, or the dispatch points in their shape.
 *  The streaming decoder is null for a capability without one, like V128 Relaxed. */
struct utf8_runes_backend_t {
    char const *name;
    sz_kernel_utf8_count_t count;
    sz_kernel_utf8_seek_t seek;
    sz_kernel_utf8_decode_t decode;
    sz_kernel_utf8_count_strings_t count_strings = nullptr;
};

/** What a column count reports: its status, the first ill-formed string and the runes before it. */
struct rune_counts_t {
    sz_status_t status;
    sz_size_t malformed_index;
    std::vector<sz_size_t> runes;
    bool operator==(rune_counts_t const &) const = default;
};

/** Counts `strings[order[i]]`, or every string, through @p count_strings over @p view, checking
 *  that validating alone, without runes, reports the same. */
inline rune_counts_t counted_strings_(sz_kernel_utf8_count_strings_t count_strings, sz_strings_view_t const &view,
                                      std::vector<sz_size_t> const *order) {
    sz_size_t const count = order ? order->size() : view.count;
    sz_size_t const *const indices = order ? order->data() : nullptr;
    rune_counts_t counted {sz_success_k, 42, std::vector<sz_size_t>(count, 42)};
    counted.status = count_strings(&view, indices, count, counted.runes.data(), &counted.malformed_index, nullptr);
    if (counted.malformed_index < count) counted.runes.resize(counted.malformed_index);
    sz_size_t malformed_alone = 42;
    expect_equal(count_strings(&view, indices, count, nullptr, &malformed_alone, nullptr), counted.status);
    expect_equal(malformed_alone, counted.malformed_index);
    return counted;
}

/** The same, one string at a time by the serial validator and counter, the oracle. */
inline rune_counts_t counted_alone_(std::vector<std::string> const &strings, std::vector<sz_size_t> const *order) {
    std::size_t const count = order ? order->size() : strings.size();
    rune_counts_t counted {sz_success_k, count, {}};
    for (std::size_t position = 0; position != count; ++position) {
        std::string const &string = strings[order ? order->at(position) : position];
        if (sz_utf8_find_malformed(string.data(), string.size()) != STRINGZILLA_NULL_CHAR) {
            counted.status = sz_invalid_utf8_k, counted.malformed_index = position;
            break;
        }
        counted.runes.push_back(kernel_result<sz_size_t>(sz_utf8_count_serial, string.data(), string.size()));
    }
    return counted;
}

/** Holds a column count to known answers: every ill-formed class at the start, middle and end of a
 *  string, runes cut between strings, empty strings, and positions reported through an order. */
inline void check_utf8_count_strings_unit_(sz_kernel_utf8_count_strings_t count_strings) {
    auto const expect = [&](std::vector<std::string> strings, rune_counts_t expected,
                            std::vector<sz_size_t> const *order = nullptr) {
        strings_layouts_t const layouts(strings);
        expect_equal(counted_strings_(count_strings, layouts.u32_tape(), order), expected);
        if (order) return;
        // Again behind a block of ASCII, so a SIMD pass judges the bytes, not a short-input path.
        strings.insert(strings.begin(), std::string(64, '.'));
        expected.runes.insert(expected.runes.begin(), 64);
        ++expected.malformed_index;
        strings_layouts_t const padded(strings);
        expect_equal(counted_strings_(count_strings, padded.u32_tape(), nullptr), expected);
    };
    // `a`, then U+00DF and U+4E2D, nothing, then U+1F600 and `x`.
    expect({"a", "\xC3\x9F\xE4\xB8\xAD", "", "\xF0\x9F\x98\x80x"}, {sz_success_k, 4, {1, 2, 0, 2}});
    expect({}, {sz_success_k, 0, {}});
    expect({"", "", ""}, {sz_success_k, 3, {0, 0, 0}});
    // The first and last scalar values of every sequence length and around the surrogates.
    expect({"\x7F", "\xC2\x80", "\xDF\xBF", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80", "\xEF\xBF\xBF",
            "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF"},
           {sz_success_k, 9, std::vector<sz_size_t>(9, 1)});

    char const *const ill_formed[] = {
        "\xC0\x80",         // overlong 2-byte
        "\xC1\xBF",         // overlong 2-byte
        "\xE0\x9F\xBF",     // overlong 3-byte
        "\xF0\x8F\xBF\xBF", // overlong 4-byte
        "\xED\xA0\x80",     // high surrogate
        "\xED\xBF\xBF",     // low surrogate
        "\xF4\x90\x80\x80", // past U+10FFFF
        "\xF5\x80\x80\x80", // lead past U+10FFFF
        "\x80",             // stray continuation
        "\xBF",             // stray continuation
        "\xF8",             // never a lead
        "\xFF",             // never a lead
        "\xC2",             // truncated 2-byte
        "\xE2\x82",         // truncated 3-byte
        "\xF0\x9F\x98",     // truncated 4-byte
    };
    rune_counts_t const second_malformed {sz_invalid_utf8_k, 1, {2}};
    for (std::string const ill : ill_formed) {
        expect({"ok", ill + "tail", "fine"}, second_malformed);
        expect({"ok", "head" + ill + "tail", "fine"}, second_malformed);
        expect({"ok", "head" + ill, "fine"}, second_malformed);
        expect({"ok", "head" + ill}, second_malformed);
        // Ending a payload of whole 64-byte blocks and 4 KB chunks, where no padding follows it.
        expect({"ok", std::string(62 - ill.size(), 'x') + ill}, second_malformed);
        expect({"ok", std::string(4094 - ill.size(), 'x') + ill}, second_malformed);
    }

    // A rune cut between neighbours is ill-formed in the first, though the bytes together are not.
    expect({"a\xE4\xB8", "\xAD" "b"}, {sz_invalid_utf8_k, 0, {}}); // "\xADb" is one escape
    expect({"x", "\xF0\x9F", "", "\x98\x80"}, {sz_invalid_utf8_k, 1, {1}});

    // An order reports the output position of the first ill-formed string, here the fourth.
    std::vector<sz_size_t> const order {3, 0, 3, 1, 2};
    expect({"ok", "\xC0\x80", "fine", "\xE6\x97\xA5\xE6\x9C\xAC"}, {sz_invalid_utf8_k, 3, {2, 2, 2}}, &order);
}

/** Holds a column count to each string checked alone, over every layout, in order and in repeating
 *  orders, with ill-formed classes, runes cut between strings, and strings spanning chunks. */
inline void check_utf8_count_strings_equivalence_(split_mix_generator_t &generator, char const *name,
                                                  sz_kernel_utf8_count_strings_t count_strings) {
    std::span<char const *const> const malformed = malformed_classes_();
    std::uniform_int_distribution<std::size_t> count_distribution(0, 60), runes_distribution(0, 40), damage(0, 3),
        malformed_distribution(0, malformed.size() - 1);
    for (std::size_t iteration = 0; iteration != scaled_iterations(100); ++iteration) {
        std::vector<std::string> strings(count_distribution(generator));
        for (std::string &string : strings) string = random_valid_utf8_(runes_distribution(generator), generator);
        std::vector<sz_size_t> order;
        if (!strings.empty()) {
            std::uniform_int_distribution<std::size_t> index_distribution(0, strings.size() - 1);
            if (iteration % 4 == 0) strings[index_distribution(generator)] = random_valid_utf8_(2000, generator);
            if (damage(generator) == 0) {
                std::string &string = strings[index_distribution(generator)];
                std::uniform_int_distribution<std::size_t> at_distribution(0, string.size());
                string.insert(at_distribution(generator), malformed[malformed_distribution(generator)]);
            }
            if (strings.size() > 1 && damage(generator) == 0) {
                std::size_t const second = 1 + index_distribution(generator) % (strings.size() - 1);
                std::string rune;
                while (rune.size() < 2) rune = random_valid_utf8_(1, generator);
                std::uniform_int_distribution<std::size_t> cut_distribution(1, rune.size() - 1);
                std::size_t const cut = cut_distribution(generator);
                strings[second - 1] += rune.substr(0, cut);
                strings[second].insert(0, rune.substr(cut));
            }
            order.resize(strings.size() + 3);
            for (sz_size_t &index : order) index = index_distribution(generator);
        }
        strings_layouts_t const layouts(strings);
        std::vector<sz_size_t> const *const selections[] = {nullptr, &order};
        for (std::vector<sz_size_t> const *selection : selections) {
            rune_counts_t const expected = counted_alone_(strings, selection);
            for (named_strings_t const &layout : layouts.all()) {
                if (counted_strings_(count_strings, layout.view, selection) == expected) continue;
                fmt::println(stderr, "{}: utf8_count_strings over {} {} differs from each string alone", name,
                             layout.name, selection ? "reordered" : "in order");
                fail_backend_(name, "a column count disagreed with counting each string");
            }
        }
    }
}

/** Counts three strings of mixed-width runes filling payloads of every ladder length, each ending
 *  where its allocation does from several sub-cache-line offsets, so a load past the end trips the
 *  address sanitizer; the strings cut runes wherever the lengths fall. */
inline void check_utf8_count_strings_safety_(sz_kernel_utf8_count_strings_t count_strings) {
    std::string const pattern =
        "a\xC3\x9F" "b\xE4\xB8\xAD" "c\xF0\x9F\x98\x80"; // "\x9Fb" and "\xADc" are one escape each
    for (sz_size_t const length : span_over(backend_ladder_lengths_))
        for (std::size_t const offset : {(std::size_t)0, (std::size_t)1, (std::size_t)7, (std::size_t)15}) {
            std::vector<char> storage(offset + length);
            for (std::size_t index = 0; index != length; ++index)
                storage[offset + index] = pattern[index % pattern.size()];
            sz_u32_t const offsets[4] = {0, static_cast<sz_u32_t>(length / 3), static_cast<sz_u32_t>(length * 2 / 3),
                                         static_cast<sz_u32_t>(length)};
            std::vector<std::string> strings;
            for (std::size_t row = 0; row != 3; ++row)
                strings.emplace_back(storage.data() + offset + offsets[row], offsets[row + 1] - offsets[row]);
            expect_equal(counted_strings_(count_strings, strings_tape_over_(storage.data() + offset, offsets), nullptr),
                         counted_alone_(strings, nullptr),
                         "A column count ending at its allocation's end disagreed with counting each string");
        }
}

/**
 *  @brief Holds one codepoint backend to the mixed-width anchor: its count, the byte offset of
 *      every codepoint, and the decoded runes at every caller capacity.
 *
 *  Mirrors @c check_sha256_unit_: driven once per backend, so a wrong constant shared by the
 *  serial-vs-SIMD agreement tests is still caught against an external ground truth.
 */
inline void check_utf8_runes_unit_(utf8_runes_backend_t const &backend) {
    // `a` (1 byte), U+00DF (2 bytes) and U+4E2D (3 bytes): 6 bytes, 3 codepoints.
    char const text[] = "a\xC3\x9F\xE4\xB8\xAD";
    sz_size_t const length = (sz_size_t)(sizeof(text) - 1);
    sz_rune_t const expected_runes[] = {0x61u, 0xDFu, 0x4E2Du};
    sz_size_t const expected_count = 3u;

    // Codepoint count is the external ground truth - not derived from a sibling kernel.
    expect_equal(kernel_result<sz_size_t>(backend.count, text, length), expected_count);

    // `sz_utf8_seek_best`: codepoint starts land at the byte offset of each rune; the
    // one-past-the-end index returns the NUL sentinel.
    sz_size_t byte_offset = 0;
    for (sz_size_t rune_index = 0; rune_index != expected_count; ++rune_index) {
        expect_equal(kernel_result<sz_cptr_t>(backend.seek, text, length, rune_index), text + byte_offset);
        sz_u8_t bytes[4];
        byte_offset += (sz_size_t)sz_rune_encode(expected_runes[rune_index], bytes);
    }
    expect_equal(kernel_result<sz_cptr_t>(backend.seek, text, length, expected_count),
                 STRINGZILLA_NULL_CHAR); // Beyond the last codepoint

    if (backend.count_strings) check_utf8_count_strings_unit_(backend.count_strings);

    // `sz_utf8_decode_best`: streaming the decoder must reproduce exactly the expected runes at
    // every caller capacity, the tiny ones landing mid-rune-sequence on each resume.
    if (!backend.decode) return;

    // The end of the text ends the input, so a truncated final sequence decodes to one U+FFFD.
    sz_rune_t tail_runes[4];
    sz_size_t tail_count = 0;
    expect_equal(kernel_result<sz_size_t>(backend.decode, "a\xE2\x82", 3, tail_runes, 4, &tail_count), 3u);
    expect_true(tail_count == 2 && tail_runes[0] == 'a' && tail_runes[1] == 0xFFFDu);

    sz_size_t const capacities[] = {1u, 2u, 3u, 16u, 64u};
    std::vector<sz_rune_t> decoded;
    for (sz_size_t capacity : capacities) {
        collect_unpacked_runes_(backend.decode, text, length, capacity, decoded);
        if (expect_equal(decoded.size(), expected_count))
            for (sz_size_t index = 0; index != expected_count; ++index)
                expect_equal(decoded[index], expected_runes[index]);
    }
}

/**
 *  @brief Cross-checks one codepoint backend against the serial kernels on random, well-formed
 *      inputs: chunk-unpacked runes, nth-codepoint byte offsets, and counts.
 *
 *  The known-answer anchor lives in @c check_utf8_runes_unit_; this differential is the only
 *  coverage that exercises the SIMD decode and seek kernels beyond it. Each input is checked at
 *  every sub-cache-line offset, over five decoder capacities.
 */
inline void check_utf8_runes_equivalence_(split_mix_generator_t &generator, utf8_runes_backend_t const &candidate) {
    std::vector<sz_rune_t> runes_serial, runes_candidate;
    std::vector<sz_cptr_t> offsets_serial;

    auto check = [&](sz_cptr_t data, sz_size_t length) {
        sz_size_t const count_reference = kernel_result<sz_size_t>(sz_utf8_count_serial, data, length);

        // `sz_utf8_seek_best`: sweep every codepoint index plus a couple past the end.
        offsets_serial.clear();
        for (sz_size_t rune_index = 0; rune_index <= count_reference + 2u; ++rune_index)
            offsets_serial.push_back(kernel_result<sz_cptr_t>(sz_utf8_seek_serial, data, length, rune_index));

        collect_unpacked_runes_(sz_utf8_decode_serial, data, length, 64u, runes_serial);
        expect_equal(runes_serial.size(), count_reference);

        expect_equal(kernel_result<sz_size_t>(candidate.count, data, length), count_reference);
        for (sz_size_t rune_index = 0; rune_index <= count_reference + 2u; ++rune_index)
            expect_equal(kernel_result<sz_cptr_t>(candidate.seek, data, length, rune_index),
                         offsets_serial[rune_index]);
        if (!candidate.decode) return;

        // `sz_utf8_decode_best`: streaming both backends must decode identical runes, and the
        // candidate must decode the same sequence at every caller capacity - a capacity below the
        // input's rune count exercises the fill-return-resume path no whole-input capacity reaches.
        sz_size_t const capacities[] = {1u, 2u, 3u, 17u, 64u};
        for (sz_size_t capacity : capacities) {
            collect_unpacked_runes_(candidate.decode, data, length, capacity, runes_candidate);
            expect_equal(runes_candidate, runes_serial);
        }
    };
    auto check_text_ = [&](std::string const &text) { check(text.data(), (sz_size_t)text.size()); };

    // Structured length ladder around the SIMD window boundaries, every codepoint count exercised.
    sz_size_t const ladder[] = {0u, 1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 200u};
    for (sz_size_t codepoints : ladder) check_text_(random_valid_utf8_(codepoints, generator));

    // Byte-exact ladder: the codepoint ladder above lands on arbitrary byte lengths, so the
    // 16/32/64-byte vector widths and their neighbours are otherwise only hit by chance.
    sz_size_t const byte_ladder[] = {15u, 16u, 17u, 31u, 32u, 33u, 47u, 48u, 63u, 64u, 65u, 127u, 128u, 129u};
    for (sz_size_t bytes : byte_ladder) check_text_(random_valid_utf8_bytes_(bytes, generator));

    // Homogeneous runs spanning several windows: the mixed generator never emits a long
    // single-width stretch, where a width-specialized fast path runs unbroken.
    char const *const uniform_runes[] = {"x", "\xD0\x9F", "\xE4\xB8\x96", "\xF0\x9F\x98\x80"};
    sz_size_t const uniform_repeats[] = {17u, 65u, 200u};
    for (char const *encoded_rune : uniform_runes)
        for (sz_size_t repeats : uniform_repeats) check_text_(uniform_utf8_run_(encoded_rune, repeats));

    // Fuzzed inputs of random codepoint counts, each placed at every sub-cache-line offset, so
    // serial-vs-ISA agreement is checked across all alignments the SIMD kernels may hit.
    std::uniform_int_distribution<std::size_t> codepoint_distribution(0, 96);
    std::size_t const inputs = scaled_iterations(1000);
    for (std::size_t iteration = 0; iteration != inputs; ++iteration) {
        std::string const text = random_valid_utf8_(codepoint_distribution(generator), generator);
        for_each_cacheline_offset_(text.size(), [&](sz_ptr_t buffer, std::size_t /*offset*/) {
            std::memcpy(buffer, text.data(), text.size());
            check(buffer, (sz_size_t)text.size());
        });
    }

    if (candidate.count_strings)
        check_utf8_count_strings_equivalence_(generator, candidate.name, candidate.count_strings);
}

/**
 *  @brief Feeds malformed / invalid UTF-8 through one backend's counting and streaming-unpack
 *      kernels, asserting no crash, in-bounds output, and consumption that never escapes the input.
 *
 *  Both kernels are total on arbitrary bytes, so both face the full malformed battery. Counting
 *  must merely survive; decoding substitutes U+FFFD for ill-formed input, and each call must report
 *  no more runes than the destination holds and never consume past the input.
 */
inline void check_utf8_runes_safety_(split_mix_generator_t &generator, utf8_runes_backend_t const &backend) {
    std::size_t const random_inputs = scaled_iterations(4000);
    if (backend.count_strings) check_utf8_count_strings_safety_(backend.count_strings);

    std::size_t const max_input_length = utf8_unit_capacity_k;
    std::vector<sz_rune_t> rune_destination;

    auto check = [&](char const *input, std::size_t input_length) {
        // Counting must survive any bytes and never report more runes than the input holds bytes.
        sz_size_t const counted = kernel_result<sz_size_t>(backend.count, input, (sz_size_t)input_length);
        expect_true(counted <= input_length, "Count reported more runes than the input holds bytes");

        // The column count over the bytes cut in two must name the first of the halves that the
        // serial validator rejects.
        if (backend.count_strings) {
            sz_u64_t const offsets[3] = {0, input_length / 2, input_length};
            std::vector<std::string> const halves = {
                std::string(input, input_length / 2),
                std::string(input + input_length / 2, input_length - input_length / 2)};
            expect_equal(counted_strings_(backend.count_strings, strings_tape_over_(input, offsets), nullptr),
                         counted_alone_(halves, nullptr),
                         "A column count over ill-formed bytes disagreed with the serial validator");
        }

        // Every emitted rune must be a valid Unicode scalar value (no surrogate, none beyond
        // U+10FFFF) - the precondition every binding relies on to convert runes without
        // re-validation - and only a full output may stop a call short of the end.
        if (!backend.decode) return;
        // The tiny capacities force the fill-and-resume path to restart inside malformed bytes,
        // which the whole-input capacity never does.
        std::size_t const capacities[] = {1, 3, max_input_length + 4};
        for (std::size_t rune_capacity : capacities) {
            rune_destination.assign(rune_capacity, (sz_rune_t)0);
            sz_size_t offset = 0;
            while (offset < input_length) {
                sz_size_t produced = 0;
                sz_size_t const consumed = kernel_result<sz_size_t>(
                    backend.decode, input + offset, (sz_size_t)(input_length - offset), rune_destination.data(),
                    (sz_size_t)rune_capacity, &produced);
                expect_true(produced <= rune_capacity, "Unpack reported more runes than the destination holds");
                expect_true(consumed != 0 && consumed <= input_length - offset, "Unpack must advance within the input");
                expect_true((produced == rune_capacity || consumed == input_length - offset),
                            "Unpack stopped short of the end without filling its output");
                for (sz_size_t rune_index = 0; rune_index != produced; ++rune_index) {
                    sz_rune_t const rune = rune_destination[rune_index];
                    expect_true(rune <= 0x10FFFFu && !(rune >= 0xD800u && rune <= 0xDFFFu),
                                "Unpack emitted a non-scalar value (surrogate or out of range)");
                }
                offset += consumed;
            }
        }
    };

    for_each_adversarial_utf8_input_(generator, random_inputs, check);

    // Valid text with a few bytes overwritten: damage surrounded by long well-formed runs, which
    // neither the battery's uniform garbage nor the well-formed equivalence corpus produces.
    std::uniform_int_distribution<std::size_t> length_distribution(1, max_input_length);
    std::uniform_int_distribution<int> byte_distribution(0, 255);
    std::uniform_int_distribution<std::size_t> codepoint_distribution(1, max_input_length / 4);
    for (std::size_t iteration = 0; iteration != random_inputs / 8 + 1; ++iteration) {
        std::string text = random_valid_utf8_(codepoint_distribution(generator), generator);
        if (text.size() > max_input_length) text.resize(max_input_length);
        for (std::size_t corruption = 0; corruption != 3; ++corruption)
            text[length_distribution(generator) % text.size()] = (char)byte_distribution(generator);
        check(text.data(), text.size());
    }
}

#pragma endregion UTF8 Runes

#pragma region UTF8 Tokens

/** One expected boundary match: the byte offset where it starts and its byte length. */
struct boundary_span_t {
    sz_size_t offset;
    sz_size_t length;
};

/**
 *  @brief Drain every match a tokenizer emits over the whole input, resuming via @c bytes_consumed
 *      so an arbitrarily small @p capacity yields the identical full match list.
 *
 *  Offsets are absolute. @p matcher is any callable with the @c sz_kernel_utf8_tokenizer_t
 *  signature - a kernel pointer or a @c cpu_best dispatch point - so newlines, whitespaces and
 *  delimiters all share this one driver, and every batch is held to the resume guarantee: a full
 *  batch consumes exactly through its last match, any other batch the whole input.
 */
template <typename matcher_type_>
void drain_matches_(matcher_type_ &&matcher, sz_cptr_t text, sz_size_t length, sz_size_t capacity,
                    std::vector<sz_size_t> &offsets, std::vector<sz_size_t> &lengths) {
    offsets.clear(), lengths.clear();
    std::vector<sz_size_t> offset_batch(capacity ? capacity : 1), length_batch(capacity ? capacity : 1);
    sz_size_t position = 0;
    while (position < length) {
        sz_size_t emitted = 0, consumed = 0;
        expect_equal(matcher(text + position, length - position, offset_batch.data(), length_batch.data(), capacity,
                             &emitted, &consumed, nullptr),
                     sz_success_k);
        sz_size_t const last_end = emitted ? offset_batch[emitted - 1] + length_batch[emitted - 1] : 0;
        expect_equal(consumed, emitted == capacity ? last_end : length - position,
                     "A full batch must resume right after its last match, any other one at the end of the input");
        for (sz_size_t index = 0; index != emitted; ++index)
            offsets.push_back(position + offset_batch[index]), lengths.push_back(length_batch[index]);
        if (consumed == 0) break; // No forward progress: stop rather than spin.
        position += consumed;
    }
}

/**
 *  @brief Reconstruct the SEGMENTS the C++/Python/Rust split iterators would yield - the gap before
 *      each match, plus the trailing gap once the input is exhausted - advancing the suffix by
 *      @c bytes_consumed after every batch.
 *
 *  This is the consumer's view, and it sees what @ref drain_matches_ structurally cannot: a
 *  @c bytes_consumed that overshoots the end of the last emitted match. The match list is identical
 *  either way, because the skipped span holds no matches - but the caller derives the next
 *  segment's start from @c bytes_consumed, so those bytes silently vanish from their segment.
 */
template <typename matcher_type_>
void reconstruct_segments_(matcher_type_ &&matcher, sz_cptr_t text, sz_size_t length, sz_size_t capacity,
                           std::vector<sz_size_t> &offsets, std::vector<sz_size_t> &lengths) {
    offsets.clear(), lengths.clear();
    std::vector<sz_size_t> offset_batch(capacity ? capacity : 1), length_batch(capacity ? capacity : 1);
    sz_size_t suffix = 0;
    for (;;) {
        sz_size_t const region = length - suffix;
        sz_size_t emitted = 0, consumed = 0;
        expect_equal(matcher(text + suffix, region, offset_batch.data(), length_batch.data(), capacity, &emitted,
                             &consumed, nullptr),
                     sz_success_k);
        expect_true(consumed <= region, "Segmenter consumed past the input");
        sz_size_t previous_end = 0;
        for (sz_size_t index = 0; index != emitted; ++index) {
            offsets.push_back(suffix + previous_end), lengths.push_back(offset_batch[index] - previous_end);
            previous_end = offset_batch[index] + length_batch[index];
        }
        if (consumed == region) { // Exhausted: the trailing segment runs to end-of-text.
            offsets.push_back(suffix + previous_end), lengths.push_back(region - previous_end);
            break;
        }
        if (consumed == 0) break; // No forward progress: stop rather than spin.
        suffix += consumed;
    }
}

/** Repeats @p pattern until the text is exactly @p bytes long, so a scan ends precisely on a
 *  vector-window or multistep edge rather than wherever a codepoint ladder happens to land. */
inline std::string exact_byte_length_(char const *pattern, std::size_t pattern_length, std::size_t bytes) {
    std::string text;
    text.reserve(bytes + pattern_length);
    while (text.size() < bytes) text.append(pattern, pattern_length);
    text.resize(bytes); // A truncated multi-byte tail sitting on the edge is itself worth probing
    return text;
}

/** One backend's UTF-8 count, newline and whitespace kernels: a capability's, or the dispatch
 *  points in their shape. V128 Relaxed has its own counter over the V128 tokenizers. */
struct utf8_tokens_backend_t {
    char const *name;
    sz_kernel_utf8_count_t count;
    sz_kernel_utf8_tokenizer_t newlines;
    sz_kernel_utf8_tokenizer_t whitespaces;
};

/** One backend's delimiter tokenizer: a capability's, or the dispatch point in its shape. */
struct utf8_delimiters_backend_t {
    char const *name;
    sz_kernel_utf8_tokenizer_t finder;
};

/**
 *  @brief Holds one backend's counting and boundary-finding kernels to the known-answer anchors:
 *      the codepoint count, and the exact (offset, length) newline and whitespace spans.
 *
 *  Mirrors @c check_sha256_unit_: driven once per backend, so a wrong constant shared by the
 *  serial-vs-SIMD agreement tests is still caught against these external ground-truth vectors.
 */
inline void check_utf8_tokens_unit_(utf8_tokens_backend_t const &backend) {
    // "aß中" is `a` (1 byte) + `ß` U+00DF (2 bytes) + `中` U+4E2D (3 bytes): 6 bytes, 3 codepoints.
    char const mixed[] = "a\xC3\x9F\xE4\xB8\xAD";
    expect_equal(kernel_result<sz_size_t>(backend.count, mixed, (sz_size_t)(sizeof(mixed) - 1)), 3u);

    auto check_boundaries_ = [](sz_kernel_utf8_tokenizer_t finder, sz_cptr_t text, sz_size_t length,
                                std::initializer_list<boundary_span_t> expected) {
        sz_size_t found_offsets[16], found_lengths[16], found = 0, consumed = 0;
        expect_equal(finder(text, length, found_offsets, found_lengths, 16u, &found, &consumed, nullptr), sz_success_k);
        expect_equal(found, expected.size());
        sz_size_t index = 0;
        for (boundary_span_t const &span : expected) {
            expect_equal(found_offsets[index], span.offset);
            expect_equal(found_lengths[index], span.length);
            ++index;
        }
    };

    // In "a\nb\r\nc" the `\n` is a length-1 newline at byte 1, and the `\r\n` is a single length-2
    // newline at byte 3 (CRLF merges into one match).
    char const newline_text[] = "a\nb\r\nc";
    check_boundaries_(backend.newlines, newline_text, (sz_size_t)(sizeof(newline_text) - 1), {{1u, 1u}, {3u, 2u}});

    // The space is a length-1 match at byte 1, the tab at byte 3, and U+200A HAIR SPACE (E2 80 8A)
    // a length-3 match at byte 5 (there is no CRLF merging in the whitespace set - each codepoint
    // is its own match). The U+200B/200C/200D (ZERO WIDTH SPACE/NON-JOINER/JOINER, E2 80 8B/8C/8D)
    // that follow are Format characters with White_Space=No and must produce NO match - this pins
    // the E2 80 [80-8A] block boundary so no backend regresses to splitting on the zero-width
    // joiners (which would shatter ZWJ emoji and Indic/Arabic words).
    char const whitespace_text[] = "a b\tc\xE2\x80\x8A"                       // ... U+200A HAIR SPACE (whitespace)
                                   "d" "\xE2\x80\x8B\xE2\x80\x8C\xE2\x80\x8D" // U+200B/200C/200D (not whitespace)
                                   "e";
    check_boundaries_(backend.whitespaces, whitespace_text, (sz_size_t)(sizeof(whitespace_text) - 1),
                      {{1u, 1u}, {3u, 1u}, {5u, 3u}});
}

/**
 *  @brief Tests one backend's UTF-8 count/newline/whitespace kernels against serial.
 *
 *  Generates random strings containing:
 *  - ASCII content (1-byte)
 *  - Multi-byte UTF-8 characters (2, 3, 4-byte) - correct and broken ones
 *  - All 25 Unicode White_Space characters (including all newlines) and CRLF sequences, both
 *    correct and partial ones
 *
 *  For each generated string, compares the codepoint count and the newline and whitespace
 *  matches (position and matched length), as match lists and as reconstructed segments.
 */
inline void check_utf8_tokens_equivalence_(split_mix_generator_t &generator, utf8_tokens_backend_t const &candidate) {
    utf8_tokens_backend_t const reference {"serial", sz_utf8_count_serial, sz_utf8_newlines_serial,
                                           sz_utf8_whitespaces_serial};

    auto check = [&](sz_cptr_t data, sz_size_t length) {
        expect_equal(kernel_result<sz_size_t>(reference.count, data, length),
                     kernel_result<sz_size_t>(candidate.count, data, length));

        // Sweep capacities: one huge (one-shot), the awkward 65/63 straddling the 64-byte AVX-512
        // window, the binding default 16, and tiny 3/1 - stressing the per-window / mid-window
        // capacity cut at every boundary.
        sz_size_t const capacities[] = {length + 64, 65, 63, 16, 3, 1};
        std::vector<sz_size_t> reference_offsets, reference_lengths, candidate_offsets, candidate_lengths;
        for (sz_size_t capacity : capacities) {
            drain_matches_(reference.newlines, data, length, capacity, reference_offsets, reference_lengths);
            drain_matches_(candidate.newlines, data, length, capacity, candidate_offsets, candidate_lengths);
            expect_equal(reference_offsets, candidate_offsets, "Mismatch in newline offsets");
            expect_equal(reference_lengths, candidate_lengths, "Mismatch in newline lengths");

            drain_matches_(reference.whitespaces, data, length, capacity, reference_offsets, reference_lengths);
            drain_matches_(candidate.whitespaces, data, length, capacity, candidate_offsets, candidate_lengths);
            expect_equal(reference_offsets, candidate_offsets, "Mismatch in whitespace offsets");
            expect_equal(reference_lengths, candidate_lengths, "Mismatch in whitespace lengths");

            // Iterator segments catch a `bytes_consumed` overshoot at a window-aligned fill.
            reconstruct_segments_(reference.newlines, data, length, capacity, reference_offsets, reference_lengths);
            reconstruct_segments_(candidate.newlines, data, length, capacity, candidate_offsets, candidate_lengths);
            expect_true(reference_offsets == candidate_offsets && reference_lengths == candidate_lengths,
                        "Mismatch in newline segments");
            reconstruct_segments_(reference.whitespaces, data, length, capacity, reference_offsets, reference_lengths);
            reconstruct_segments_(candidate.whitespaces, data, length, capacity, candidate_offsets, candidate_lengths);
            expect_true(reference_offsets == candidate_offsets && reference_lengths == candidate_lengths,
                        "Mismatch in whitespace segments");
        }
    };

    // Strings that shouldn't affect the control flow
    static char const *const utf8_content[] = {
        // Various ASCII strings
        "",
        "a",
        "hello",
        "012",
        "3456789",
        // 2-byte Cyrillic П (U+041F), Armenian Ս (U+054D), and Greek Pi π (U+03C0)
        "\xD0\x9F",
        "\xD5\xA5",
        "\xCF\x80",
        // 3-byte characters
        "\xE0\xA4\xB9", // Hindi ह (U+0939)
        "\xE1\x88\xB4", // Ethiopic ሴ (U+1234)
        "\xE2\x9C\x94", // Check mark ✔ (U+2714)
        // 4-byte emojis: U+1F600 (😀), U+1F601 (😁), U+1F602 (😂)
        "\xF0\x9F\x98\x80",
        "\xF0\x9F\x98\x81",
        "\xF0\x9F\x98\x82",
        // Characters with bytes in 0x80-0x8F range (tests unsigned comparison in SIMD)
        "\xE2\x82\x80", // U+2080 SUBSCRIPT ZERO (has 0x80 suffix, not whitespace)
        "\xE2\x84\x8A", // U+210A SCRIPT SMALL G (has 0x8A like HAIR SPACE suffix)
        "\xE2\x84\x8D", // U+210D DOUBLE-STRUCK H (has 0x8D suffix)
        // Near-miss characters (same prefix as whitespace but different suffix)
        "\xE2\x80\xB0", // U+2030 PER MILLE SIGN (E2 80 prefix like whitespace range)
        "\xE2\x80\xBB", // U+203B REFERENCE MARK (E2 80 prefix)
        "\xE2\x81\xA0", // U+2060 WORD JOINER (E2 81 prefix like MMSP)
        "\xE3\x80\x81", // U+3001 IDEOGRAPHIC COMMA (E3 80 prefix like IDEOGRAPHIC SPACE)
        "\xE3\x80\x82", // U+3002 IDEOGRAPHIC FULL STOP
        // More 4-byte sequences for boundary handling
        "\xF0\x9F\x8E\x89", // U+1F389 PARTY POPPER 🎉
        "\xF0\x9F\x92\xA9", // U+1F4A9 PILE OF POO 💩
    };

    // Special characters that will affect control flow
    static char const *const special_chars[26] = {
        "\x09",         "\x0A",         "\x0B",         "\x0C",         "\x0D",         " ", // 1-byte (6)
        "\xC2\x85",     "\xC2\xA0",     "\r\n",                                              // 2-byte (2)
        "\xE1\x9A\x80", "\xE2\x80\x80", "\xE2\x80\x81", "\xE2\x80\x82", "\xE2\x80\x83",      // 3-byte
        "\xE2\x80\x84", "\xE2\x80\x85", "\xE2\x80\x86", "\xE2\x80\x87", "\xE2\x80\x88",      // 3-byte
        "\xE2\x80\x89", "\xE2\x80\x8A", "\xE2\x80\xA8", "\xE2\x80\xA9", "\xE2\x80\xAF",      // 3-byte
        "\xE2\x81\x9F", "\xE3\x80\x80",                                                      // 3-byte
    };

    std::size_t const utf8_content_count = span_over(utf8_content).size();
    std::size_t const special_delimiter_count = span_over(special_chars).size();
    std::size_t const total_strings_to_sample = utf8_content_count + special_delimiter_count;
    std::uniform_int_distribution<std::size_t> content_dist(0, total_strings_to_sample - 1);

    // Byte-exact edges. The vector windows are 16/32/64 bytes wide, but these scanners advance 14
    // bytes per step on NEON, 30 on AVX2 and 62 on AVX-512, so multiples of both families - and
    // their neighbours - are pinned here. The repeated pattern carries a CRLF, a 3-byte U+2028 LINE
    // SEPARATOR and a 2-byte U+00A0 NO-BREAK SPACE, so a length cut mid-sequence leaves a truncated
    // delimiter sitting exactly on the edge.
    static sz_size_t const byte_lengths[] = {13, 14, 15,  16,  17,  27,  28,  29,  30,  31,  32, 33, 41,
                                             42, 43, 55,  56,  57,  59,  60,  61,  62,  63,  64, 65, 89,
                                             90, 91, 123, 124, 125, 127, 128, 129, 185, 186, 187};
    char const edge_pattern[] = "ab\r\ncd\xE2\x80\xA8" // Split, or the hex escape would swallow the `ef` after it
                                "ef\xC2\xA0gh";
    for (sz_size_t bytes : byte_lengths) {
        std::string const text = exact_byte_length_(edge_pattern, sizeof(edge_pattern) - 1, bytes);
        check(text.data(), (sz_size_t)text.size());
    }

    // Homogeneous runs several windows long: an all-match and an all-miss window drive the
    // classifier's saturated paths, which the mixed corpora below never reach.
    std::string const uniform_runs[] = {std::string(200, 'a'),      std::string(200, ' '),
                                        std::string(200, '\n'),     repeat("\r\n", 100),
                                        repeat("\xC2\xA0", 100),    repeat("\xE3\x80\x80", 70),
                                        repeat("\xE4\xB8\xAD", 70), repeat("\xF0\x9F\x98\x80", 50)};
    for (std::string const &run : uniform_runs) check(run.data(), (sz_size_t)run.size());

    // Random strings of at least 4 KB each, drained through six capacities down to 1, re-entering
    // the kernel once per match. The iteration count is this family's share of the suite budget,
    // sized against its siblings.
    std::size_t const min_text_length = 4000, iterations = scaled_iterations(250);
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::string text;

        // Build up a random string of at least `min_text_length` bytes
        while (text.size() < min_text_length) {
            std::size_t random_content_index = content_dist(generator);
            if (random_content_index < utf8_content_count) { text.append(utf8_content[random_content_index]); }
            else { text.append(special_chars[random_content_index - utf8_content_count]); }
        }
        check(text.data(), text.size());

        // Replace 10% of the bytes with NUL, breaking many valid codepoints
        std::size_t num_bytes_to_corrupt = text.size() / 10;
        std::uniform_int_distribution<std::size_t> byte_index_dist(0, text.size() - 1);
        for (std::size_t i = 0; i < num_bytes_to_corrupt; ++i) {
            std::size_t byte_index = byte_index_dist(generator);
            text[byte_index] = '\0';
        }
        check(text.data(), text.size());

        // Swap 10% of bytes at random positions, creating malformed UTF-8 sequences
        for (std::size_t i = 0; i < num_bytes_to_corrupt; ++i) {
            std::size_t byte_index_1 = byte_index_dist(generator);
            std::size_t byte_index_2 = byte_index_dist(generator);
            std::swap(text[byte_index_1], text[byte_index_2]);
        }
        check(text.data(), text.size());
    }

    // Rerun count/newline/whitespace equivalence at every sub-cache-line byte offset, so the SIMD
    // load alignment, not just the content, is swept against the serial reference.
    std::string alignment_probe;
    while (alignment_probe.size() < 256) {
        std::size_t random_content_index = content_dist(generator);
        if (random_content_index < utf8_content_count) { alignment_probe.append(utf8_content[random_content_index]); }
        else { alignment_probe.append(special_chars[random_content_index - utf8_content_count]); }
    }
    for_each_cacheline_offset_(alignment_probe.size(), [&](sz_ptr_t buffer, std::size_t /*offset*/) {
        std::memcpy(buffer, alignment_probe.data(), alignment_probe.size());
        check(buffer, alignment_probe.size());
    });
}

/** Drives one backend's newline and whitespace finders through the malformed-input battery (named
 *  adversarial shapes, all 256 single bytes, all 65,536 byte pairs, and random garbage at every
 *  sub-cache-line alignment), asserting they survive, stay in bounds, and never report a
 *  @c bytes_consumed past the input. */
inline void check_utf8_tokens_safety_(split_mix_generator_t &generator, utf8_tokens_backend_t const &backend) {
    static constexpr std::size_t max_input_length = utf8_unit_capacity_k;
    auto check = [&](char const *input, std::size_t input_length) {
        sz_size_t boundary_offsets[max_input_length + 1], boundary_lengths[max_input_length + 1];
        auto check_boundaries_ = [&](sz_kernel_utf8_tokenizer_t finder, char const *finder_name) {
            sz_size_t found = 0, bytes_consumed = 0;
            expect_equal(finder(input, (sz_size_t)input_length, boundary_offsets, boundary_lengths,
                                (sz_size_t)(max_input_length + 1), &found, &bytes_consumed, nullptr),
                         sz_success_k);
            expect_true(bytes_consumed <= input_length, "Boundary finder consumed past the input");
            for (sz_size_t index = 0; index != found; ++index) {
                if (boundary_offsets[index] + boundary_lengths[index] <= input_length) continue;
                fmt::println(stderr, "{} {} emitted out-of-bounds boundary (offset={} len={}, input={})", backend.name,
                             finder_name, (std::size_t)boundary_offsets[index], (std::size_t)boundary_lengths[index],
                             input_length);
                print_utf8_test_bytes_("input", {input, input_length});
                expect_true(false, "Boundary finder emitted a span outside the input");
            }
        };
        check_boundaries_(backend.newlines, "newline finder");
        check_boundaries_(backend.whitespaces, "whitespace finder");
    };
    for_each_adversarial_utf8_input_(generator, scaled_iterations(10000), check);
}

/** Known-answer checks of one UTF-8 delimiter segmenter on simple, hand-verifiable inputs, and on
 *  capacity-limited batches whose resume offset must land on the last emitted delimiter. */
inline void check_utf8_delimiters_unit_(utf8_delimiters_backend_t const &backend) {
    struct {
        char const *text;
        sz_size_t length, expected_offset, expected_length, expected_count;
    } const cases[] = {
        {"abc def", 7, 3, 1, 1},               // ASCII space (Zs) at byte 3
        {"hello", 5, 0, 0, 0},                 // all letters, no delimiter
        {"ab,", 3, 2, 1, 1},                   // ASCII comma (Po) at byte 2
        {"ab\xC2\xA0", 4, 2, 2, 1},            // U+00A0 NO-BREAK SPACE (Zs), 2 bytes at byte 2
        {"ab\xE2\x80\x94", 5, 2, 3, 1},        // U+2014 EM DASH (Pd), 3 bytes at byte 2
        {"ab\xF0\x9F\x98\x80", 6, 2, 4, 1},    // U+1F600 GRINNING FACE (So), 4 bytes at byte 2
        {"a\xC3\x9F\xE4\xB8\xAD", 6, 0, 0, 0}, // a + U+00DF + U+4E2D, all letters
        // U+FF0C FULLWIDTH COMMA, the last BMP block with delimiters
        {"a\xEF\xBC\x8C", 4, 1, 3, 1},
        // U+3000 IDEOGRAPHIC SPACE
        {"a\xE3\x80\x80", 4, 1, 3, 1},
        // U+FF21 FULLWIDTH LATIN CAPITAL LETTER A, next to the block of U+FF0C
        {"a\xEF\xBC\xA1", 4, 0, 0, 0},
        // empty input
        {"", 0, 0, 0, 0},
    };

    // Capacity-limited resume: when the output fills before the input is exhausted,
    // `bytes_consumed` must land exactly on the end of the last emitted delimiter. A window whose
    // delimiters fill the capacity exactly leaves no residue in the kernel's hit mask, and a driver
    // keying the resume offset off that residue instead advances to the vector window's edge,
    // swallowing every undelimited byte in between. Each probe therefore places its last emitted
    // delimiter far from that edge, so the correct and the buggy answer differ.
    struct resume_case_t {
        std::string text;
        sz_size_t capacity, expected_consumed;
    };
    std::vector<resume_case_t> resume_cases;
    {
        // One ASCII space at byte 1, then 62 letters running past the widest vector window.
        std::string text = "a ";
        text.append(62, 'b');
        text += " c";
        resume_cases.push_back({text, 1u, 2u});
    }
    {
        // Two delimiters well inside the first window; a capacity of 2 fills exactly on the second.
        std::string text = "a b,";
        text.append(60, 'c');
        text += " d";
        resume_cases.push_back({text, 2u, 4u});
    }
    {
        // A 3-byte delimiter, U+2014 EM DASH, ends at byte 5, with letters up to the window edge.
        std::string text = "ab\xE2\x80\x94";
        text.append(59, 'd');
        text += " e";
        resume_cases.push_back({text, 1u, 5u});
    }

    std::vector<sz_size_t> offsets, lengths;
    for (auto const &one : cases) {
        drain_matches_(backend.finder, one.text, one.length, one.length + 1, offsets, lengths);
        if (expect_equal(offsets.size(), one.expected_count, "Delimiter count mismatch") && one.expected_count) {
            expect_equal(offsets[0], one.expected_offset, "Delimiter offset mismatch");
            expect_equal(lengths[0], one.expected_length, "Delimiter length mismatch");
        }
    }
    // A multi-byte delimiter straddling every vector window edge up to 128 bytes is found whole.
    for (std::string const &delimiter : {std::string("\xE3\x80\x81"), std::string("\xF0\x9F\x98\x80")})
        for (sz_size_t prefix = 0; prefix != 128; ++prefix) {
            std::string text(prefix, 'a');
            text += delimiter + "b";
            drain_matches_(backend.finder, text.data(), (sz_size_t)text.size(), (sz_size_t)text.size() + 1, offsets,
                           lengths);
            expect_true(offsets.size() == 1 && offsets[0] == prefix && lengths[0] == delimiter.size(),
                        "Delimiter straddling a window edge was missed or split");
        }
    for (resume_case_t const &one : resume_cases) {
        sz_size_t batch_offsets[4], batch_lengths[4], emitted = 0, consumed = 0;
        expect_true(one.capacity <= 4, "Resume probe capacity outgrew its output buffers");
        expect_equal(backend.finder(one.text.data(), (sz_size_t)one.text.size(), batch_offsets, batch_lengths,
                                    one.capacity, &emitted, &consumed, nullptr),
                     sz_success_k);
        expect_equal(emitted, one.capacity, "Capacity-limited batch should fill the output");
        expect_equal(batch_offsets[emitted - 1] + batch_lengths[emitted - 1], one.expected_consumed,
                     "Last emitted delimiter ends elsewhere than the probe expects");
        expect_equal(consumed, one.expected_consumed,
                     "Resume offset must be the end of the last emitted delimiter, not the vector window's edge");
    }
}

/** Cross-checks one UTF-8 delimiter segmenter against serial on random, well-formed inputs: the
 *  full (offset, length) match list must agree, both in one shot and when a tiny capacity drains
 *  the candidate through its @c bytes_consumed resume path. */
inline void check_utf8_delimiters_equivalence_(split_mix_generator_t &generator,
                                               utf8_delimiters_backend_t const &candidate) {
    sz_kernel_utf8_tokenizer_t const finder_serial = sz_utf8_delimiters_serial;
    std::vector<sz_size_t> serial_offsets, serial_lengths, candidate_offsets, candidate_lengths, resumed_offsets,
        resumed_lengths;

    auto check = [&](sz_cptr_t data, sz_size_t length) {
        drain_matches_(finder_serial, data, length, length + 1, serial_offsets, serial_lengths);
        drain_matches_(candidate.finder, data, length, length + 1, candidate_offsets, candidate_lengths);
        expect_equal(candidate_offsets, serial_offsets, "Mismatch in delimiter offsets");
        expect_equal(candidate_lengths, serial_lengths, "Mismatch in delimiter lengths");
        // Resume path: a capacity of 3 forces re-entry, and the accumulated list must still match.
        drain_matches_(candidate.finder, data, length, 3u, resumed_offsets, resumed_lengths);
        expect_equal(resumed_offsets, serial_offsets, "Resume-path delimiter offsets diverged");
        expect_equal(resumed_lengths, serial_lengths, "Resume-path delimiter lengths diverged");

        // Segment-level (iterator) equivalence, mirroring the newline/whitespace differential:
        // sweep the capacities that straddle the 64-byte vector window, so a batch filling exactly
        // at a window edge is caught. The delimiter lists above stay identical under such a fill -
        // only the segments shift.
        sz_size_t const capacities[] = {length + 64, 65, 64, 63, 16, 3, 2, 1};
        reconstruct_segments_(finder_serial, data, length, length + 64, serial_offsets, serial_lengths);
        for (sz_size_t capacity : capacities) {
            reconstruct_segments_(candidate.finder, data, length, capacity, candidate_offsets, candidate_lengths);
            expect_equal(candidate_offsets, serial_offsets, "Mismatch in delimiter segment offsets");
            expect_equal(candidate_lengths, serial_lengths, "Mismatch in delimiter segment lengths");
        }
    };

    sz_size_t const ladder[] = {0u, 1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 200u};
    for (sz_size_t codepoints : ladder) {
        std::string const text = random_valid_utf8_(codepoints, generator);
        check(text.data(), (sz_size_t)text.size());
    }

    // The ladder above counts codepoints, so a byte-exact window edge is only hit by accident.
    // These lengths land on and beside the 16/32/64-byte vector windows, with a 3-byte U+2014 EM
    // DASH in the pattern so a cut can leave a truncated delimiter on the edge itself.
    char const edge_pattern[] = "ab cd,ef\xE2\x80\x94gh";
    sz_size_t const byte_lengths[] = {15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u};
    for (sz_size_t bytes : byte_lengths) {
        std::string const text = exact_byte_length_(edge_pattern, sizeof(edge_pattern) - 1, bytes);
        check(text.data(), (sz_size_t)text.size());
    }

    // Homogeneous runs several windows long: all-letter, all-space and all-delimiter windows drive
    // the saturated classifier paths that the mixed corpora never reach.
    std::string const uniform_runs[] = {std::string(200, 'a'), std::string(200, ' '), std::string(200, ','),
                                        repeat("\xE2\x80\x94", 70), repeat("\xE4\xB8\xAD", 70)};
    for (std::string const &run : uniform_runs) check(run.data(), (sz_size_t)run.size());

    std::uniform_int_distribution<std::size_t> codepoint_distribution(0, 300);
    std::size_t const inputs = scaled_iterations(700);
    for (std::size_t iteration = 0; iteration != inputs; ++iteration) {
        std::string const text = random_valid_utf8_(codepoint_distribution(generator), generator);
        // The probe buffer itself is handed to the kernels: copying it back into a fresh
        // `std::string` would hand them whatever alignment the allocator picked, and the sweep
        // would test one alignment repeatedly.
        for_each_cacheline_offset_(text.size(), [&](sz_ptr_t buffer, std::size_t /*offset*/) {
            std::memcpy(buffer, text.data(), text.size());
            check(buffer, (sz_size_t)text.size());
        });
    }
}

/** Feeds malformed UTF-8 to a delimiter segmenter, asserting in-bounds, ascending, valid spans. */
inline void check_utf8_delimiters_safety_(split_mix_generator_t &generator, utf8_delimiters_backend_t const &backend) {
    std::vector<sz_size_t> offsets, lengths;

    // Malformed bytes meet a capacity too small to hold the batch, so the resume path - not just
    // the one-shot drain - must keep emitting in-bounds, ascending, well-formed spans.
    auto check = [&](char const *input, std::size_t input_length) {
        sz_size_t const capacities[] = {(sz_size_t)input_length + 1, 3u, 2u, 1u};
        for (sz_size_t capacity : capacities) {
            drain_matches_(backend.finder, input, (sz_size_t)input_length, capacity, offsets, lengths);
            sz_size_t previous_end = 0;
            for (std::size_t index = 0; index != offsets.size(); ++index) {
                expect_true(lengths[index] >= 1u && lengths[index] <= 4u,
                            "Delimiter matched an impossible byte length");
                expect_true(offsets[index] + lengths[index] <= input_length, "Delimiter match span outside the input");
                expect_true(offsets[index] >= previous_end, "Delimiter matches must be ascending and non-overlapping");
                previous_end = offsets[index] + lengths[index];
            }
        }
    };

    for_each_adversarial_utf8_input_(generator, scaled_iterations(2500), check);
}

#pragma endregion UTF8 Tokens

#pragma region UTF8 Wordbreaks

/** Hand-checked UAX-29 word-break golden vectors: each source text and its expected words. */
inline utf8_unit_case_t const utf8_wordbreaks_unit_cases[] = {
    {""sv, {}},
    {"a"sv, {"a"sv}},
    {"don't"sv, {"don't"sv}},                                             // WB6/7: apostrophe bridges letter runs
    {"3,14"sv, {"3,14"sv}},                                               // WB11/12: comma between digits
    {"3,"sv, {"3"sv, ","sv}},                                             // digit then bare comma breaks
    {"can't_stop"sv, {"can't_stop"sv}},                                   // WB13a/b: ExtendNumLet underscore
    {"a\r\nb"sv, {"a"sv, "\r\n"sv, "b"sv}},                               // WB3: CR x LF stay together
    {"\xE4\xBD\xA0\xE5\xA5\xBD"sv, {"\xE4\xBD\xA0"sv, "\xE5\xA5\xBD"sv}}, // CJK: each ideograph is its own word
    {"Hello, world!"sv, {"Hello"sv, ","sv, " "sv, "world"sv, "!"sv}},     // letter/punct/space boundaries
};

/** Segment @p text with @p forward, whole and resumed after every segment, and assert the segments
 *  have exactly @p expected_lengths. */
inline void check_utf8_segment_lengths_(char const *label, sz_kernel_utf8_segmenter_t forward, std::string const &text,
                                        std::vector<sz_size_t> const &expected_lengths) {
    static sz_size_t const capacities[] = {utf8_segment_batch_k, 1};
    for (sz_size_t const capacity : capacities) {
        utf8_segment_cursor_t cursor = utf8_segment_cursor_make_(forward, text.data(), text.size(), capacity);
        sz_size_t start = 0, length = 0;
        for (sz_size_t const expected : expected_lengths) {
            sz_bool_t const more = utf8_segment_cursor_next_(cursor, start, length);
            expect_true(more && label, "segment golden emitted fewer segments than expected");
            expect_true(length == expected && label, "segment golden length mismatch");
        }
        expect_true(!utf8_segment_cursor_next_(cursor, start, length) && label,
                    "segment golden emitted extra segments");
    }
}

/** WB6/WB7/WB11/WB12 deferred-mid goldens: a Mid* (`,` `:` `'` `"`) whose WB4-ignorable lookahead
 *  run crosses every SIMD window width (16/64 bytes) before the bridge completes or fails on the
 *  far side. Regression corpus for the cross-window bridge-shadow carry: a failed bridge must still
 *  emit the break at the mid, keep WB7a's Hebrew x Single_Quote join, and leave the mid as the
 *  effective left context. */
inline void check_utf8_wordbreaks_deferred_mid_(utf8_segment_backend_t const &backend) {
    static sz_size_t const run_lengths[] = {3, 8, 15, 30, 31, 32, 33, 100};
    static char const combining_grave[] = "\xCC\x80";   // U+0300, Word_Break=Extend
    static char const hebrew_he[] = "\xD7\x94";         // U+05D4, Hebrew_Letter
    static char const emoji[] = "\xF0\x9F\x98\x80";     // U+1F600, Extended_Pictographic
    static char const zwj[] = "\xE2\x80\x8D";           // U+200D, ZWJ
    static char const math_five[] = "\xF0\x9D\x9F\x97"; // U+1D7D7, astral Numeric

    struct word_lengths_case_t {
        std::string text;
        std::vector<sz_size_t> lengths;
    };
    std::vector<word_lengths_case_t> goldens;
    for (sz_size_t const run : run_lengths) {
        std::string marks;
        for (sz_size_t i = 0; i != run; ++i) marks += combining_grave;
        sz_size_t const marks_size = marks.size();
        goldens.push_back({"5," + marks + "6", {3 + marks_size}});                                // WB11 completes
        goldens.push_back({"5," + marks + math_five, {6 + marks_size}});                          // WB11 astral Numeric
        goldens.push_back({"a:" + marks + "b", {3 + marks_size}});                                // WB6 completes
        goldens.push_back({hebrew_he + std::string("\"") + marks + hebrew_he, {5 + marks_size}}); // WB7b completes
        goldens.push_back({"5," + marks + "a", {1, 1 + marks_size, 1}});                          // WB11 fails
        goldens.push_back({"a:" + marks + "5", {1, 1 + marks_size, 1}});                          // WB6 fails
        goldens.push_back({"5," + marks, {1, 1 + marks_size}});                               // fails at end-of-text
        goldens.push_back({"5," + marks + ",5", {1, 1 + marks_size, 1, 1}});                  // fails into a 2nd mid
        goldens.push_back({hebrew_he + std::string("'") + marks + "x", {4 + marks_size}});    // WB7 completes
        goldens.push_back({hebrew_he + std::string("'") + marks + "5", {3 + marks_size, 1}}); // WB7a keeps the quote
        goldens.push_back({hebrew_he + std::string("\"") + marks + "x", {2, 1 + marks_size, 1}}); // WB7b fails
        goldens.push_back({"a:" + marks + zwj + emoji, {1, 8 + marks_size}}); // fails; WB3c joins the pictograph
    }
    goldens.push_back({std::string("5,") + emoji, {1, 1, 4}}); // astral lookahead right after the mid

    for (word_lengths_case_t const &golden : goldens)
        check_utf8_segment_lengths_(backend.name, backend.finder, golden.text, golden.lengths);
}

/** UAX-29 word-break corner motifs for the random corpus: Mid-bridges, MidNum, RI parity, etc. */
inline std::string_view const utf8_wordbreaks_motifs[] = {
    "don't"sv,                                // WB6/7: apostrophe bridges two letter runs
    "l'avion"sv,                              // WB7a/b: leading apostrophe shape
    "can't_stop"sv,                           // WB13a/b: ExtendNumLet underscore keeps the word whole
    "3,14"sv,                                 // WB11/12: comma between digits stays one word
    "1,2,3"sv,                                // chained numeric MidNum grouping
    "3,"sv,                                   // digit then bare comma: break after the number
    "Hello, world!"sv,                        // punctuation/space boundaries between letter runs
    "\xE4\xBD\xA0\xE5\xA5\xBD"sv,             // CJK: each ideograph is its own word
    "\xEC\x95\x88\xEB\x85\x95"sv,             // Hangul syllables are word chars
    "\xD7\xA9\xD7\x9C\xD7\x95\xD7\x9D"sv,     // Hebrew letter run
    "\xD7\x90\x27\xD7\x91"sv,                 // Hebrew aleph + apostrophe + bet (WB7a single-quote)
    "\xE3\x82\xAB\xE3\x82\xBF\xE3\x82\xAB"sv, // Katakana run (WB13 Katakana x Katakana)
    "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv,     // Regional-Indicator pair (WB15/16 parity)
    "\xF0\x9F\x87\xBA\x61\xF0\x9F\x87\xB8"sv, // RI ASCII RI: parity reset between flags
    "word\xC2\xB7word"sv,                     // U+00B7 MIDDLE DOT as MidLetter between letters
};

/** Multi-window seam regressions, each over 64 bytes: WB15/16 Regional_Indicator parity and the
 *  WB6/7/11/12 Mid-bridge carry state, pinned across the 64-byte window boundary. Stored as raw
 *  bytes for the differential driver to feed to serial-vs-ISA directly, with no inline asserts. */
inline std::string_view const utf8_wordbreaks_seam_regressions[] = {
    // adjacent malformed leads, more in one window than well-formed text can start
    "\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1" //
    "\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1" //
    " h\xC3\xA0 n\xE1\xBB\x99i. ph\xE1\xBB\x91 ab"                                     //
    " and a well-formed tail that fills the second window"sv,
    // ri_after_newline (65 bytes)
    "\xE3\x82\xAB\x2D\x0A\xF0\x9F\x87\xA6\x62\xC2\xAD\xF0\x9F\x87\xA6\xCC\x80\x0A\x5F\xF0\x9F\x87\xA6" //
    "\xF0\x9F\x87\xA6\xC2\xAD\x0A\xCC\x88\xF0\x9F\x87\xBA\xF0\x9F\x8F\xBB\xCC\x88\xC2\xAD\xE2\x81\xA0" //
    "\xCC\x88\xF0\x9F\x87\xA6\xF0\x9F\x87\xA6\xE4\xB8\xAD\xE2\x81\xA0\x5F"sv,
    // ri_word_joiner (82 bytes)
    "\x5F\x27\xF0\x9F\x87\xBA\xE4\xB8\xAD\xCC\x81\xF0\x9F\x87\xA6\xF0\x9F\x87\xA6\x5F\xCC\x88\x5F\xD7" //
    "\x90\x2D\xE2\x93\x82\xCC\x80\x62\xF0\x9F\x87\xA6\xE2\x81\xA0\xF0\x9F\x87\xBA\xCC\x80\xCC\x88\xF0" //
    "\x9F\x8F\xBB\xF0\x9F\x87\xBA\xCC\x81\xF0\x9F\x87\xBA\x0A\xC2\xAD\xF0\x9F\x87\xBA\xCC\x88\xE3\x82" //
    "\xAB\x5F\x27\x2E\xCC\x88\x0A\xE4\xB8\xAD"sv,
    // wb12_bridge (78 bytes)
    "\x5F\xE2\x81\xA0\x5F\x35\x2C\xF0\x9F\x98\x80\x27\xF0\x9F\x98\x80\x5F\xCC\x88\xCC\x81\xE4\xB8\xAD" //
    "\xE2\x81\xA0\x5F\x62\xCC\x80\x61\xE4\xB8\xAD\xE3\x82\xAB\x35\xE2\x81\xA0\xCC\x88\xCC\x88\xF0\x9F" //
    "\x8F\xBB\xCC\x88\xE2\x81\xA0\xCC\x80\xCC\x81\x27\x35\xCC\x80\xE4\xB8\xAD\xCC\x81\xE2\x80\x8D\xC3" //
    "\xA9\xE3\x80\x80\x35\x27"sv,
};

/** @p link_count Katakana codepoints (WB13 Katakana × Katakana), into @p out, cleared first. */
inline void utf8_wordbreaks_dense_katakana_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) out.append(encoded_rune_(0x30AB)); // カ
}

/** Numeric run with MidNum and Extend marks, @p link_count groups (WB11/12 + Extend), to @p out. */
inline void utf8_wordbreaks_dense_numeric_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append("12");
        out.append(encoded_rune_(0x0301)); // Extend combining mark inside a number
        out.append(",34 ");                // MidNum comma
    }
}

/** MidLetter (`'` and U+00B7) between letters, @p link_count dense groups (WB6/7), into @p out. */
inline void utf8_wordbreaks_dense_midletter_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x0061));                         // 'a'
        out.append(encoded_rune_((index & 1u) ? 0x00B7 : 0x0027)); // MIDDLE DOT or apostrophe
        out.append(encoded_rune_(0x0062));                         // 'b'
    }
}

/** Hebrew letters bridged by single-quote, @p link_count groups (WB7a Hebrew_Letter MidLetter),
 *  into @p out. */
inline void utf8_wordbreaks_dense_hebrew_quote_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x05D0)); // א
        out.append(encoded_rune_(0x0027)); // single quote
        out.append(encoded_rune_(0x05D1)); // ב
    }
}

/** Stream the word family's high-density homogeneous runs (each spans several 64-byte windows) to
 *  @p sink. */
inline void utf8_wordbreaks_dense_runs_(split_mix_generator_t &generator, utf8_run_sink_t sink, void *context) {
    std::string scratch;
    std::size_t const wide_count = std::uniform_int_distribution<std::size_t>(60, 220)(generator);
    utf8_dense_regional_indicators_(scratch, generator, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_wordbreaks_dense_katakana_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_wordbreaks_dense_numeric_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_wordbreaks_dense_midletter_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_wordbreaks_dense_hebrew_quote_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
}

/** Stream the word family's long-range straddling constructions for a given @p gap to @p sink. */
inline void utf8_wordbreaks_straddles_(split_mix_generator_t &generator, std::size_t gap, utf8_run_sink_t sink,
                                       void *context) {
    std::string scratch;
    utf8_dense_regional_indicators_(scratch, generator, gap);
    scratch.append("a"); // ASCII tail forces the WB15/16 parity decision after the long run
    sink(context, scratch.data(), scratch.size());
    utf8_wordbreaks_dense_midletter_(scratch, gap), sink(context, scratch.data(), scratch.size());
}

/** Word snippets: apostrophe/underscore bridges, numeric groups, CJK/Hangul/Hebrew/Katakana. */
inline char const *const utf8_wordbreaks_snippets[] = {
    "don't ",
    "can't_stop ",
    "3,14 ",
    "1,2,3 ",
    "Hello, world! ",
    "\xE4\xBD\xA0\xE5\xA5\xBD",         // CJK ideographs
    "\xEC\x95\x88\xEB\x85\x95",         // Hangul syllables
    "\xD7\xA9\xD7\x9C\xD7\x95\xD7\x9D", // Hebrew run
    "\xE3\x82\xAB\xE3\x82\xBF ",        // Katakana
    "word\xC2\xB7word ",                // MIDDLE DOT MidLetter
    "a b ",
    "_a ",
    "\xCE\xBA\xCE\xB1\xCE\xBB\xCE\xAC ",                 // Greek word carrying a tonos
    "\xD0\x9C\xD0\xBE\xD1\x81\xD0\xBA\xD0\xB2\xD0\xB0 ", // Cyrillic word
    "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 ",         // Arabic word
    "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7ok ",       // Arabic abutting Latin: WB5 across a bidi transition
};

/** Word alphabet, biased toward family snippets and motifs (WB6/7/11/12/13/15/16). */
inline utf8_corpus_alphabet_t const utf8_wordbreaks_alphabet = {
    span_over(utf8_wordbreaks_snippets),
    span_over(utf8_default_boundary_codepoints),
    {{40, 15, 10, 30, 5}}, // snippet, boundary, astral, motif, malformed
};

/** One motif per UAX-29 Word_Break rule, tagged with the direction it demonstrates. Rules with
 *  both senses also carry an opposite-direction motif, since the gate compares serial against
 *  each capability on every motif. */
inline utf8_rule_case_t const utf8_wordbreaks_rule_cases[] = {
    {"WB3", utf8_rule_joins_k, "\r\n"sv},                                  // CR x LF (no break)
    {"WB3a", utf8_rule_breaks_k, "\rb"sv},                                 // (Newline|CR|LF) / break after CR
    {"WB3b", utf8_rule_breaks_k, "a\n"sv},                                 // / (Newline|CR|LF) break before LF
    {"WB3c", utf8_rule_joins_k, "\xE2\x80\x8D\xF0\x9F\x98\x80"sv},         // ZWJ x Extended_Pictographic (no break)
    {"WB3d", utf8_rule_joins_k, "  "sv},                                   // WSegSpace x WSegSpace (no break)
    {"WB4", utf8_rule_joins_k, "a\xCC\x81"sv},                             // X (Extend|Format|ZWJ)* absorbed
    {"WB5", utf8_rule_joins_k, "ab"sv},                                    // AHLetter x AHLetter
    {"WB6", utf8_rule_joins_k, "a'b"sv},                                   // AHLetter x (MidLetter) AHLetter
    {"WB7", utf8_rule_joins_k, "a'b"sv},                                   // AHLetter (MidLetter) x AHLetter
    {"WB7a", utf8_rule_joins_k, "\xD7\x90'"sv},                            // Hebrew_Letter x Single_Quote
    {"WB7b", utf8_rule_joins_k, "\xD7\x90\"\xD7\x90"sv},                   // Hebrew_Letter x Double_Quote Hebrew_Letter
    {"WB7c", utf8_rule_joins_k, "\xD7\x90\"\xD7\x90"sv},                   // Hebrew_Letter Double_Quote x Hebrew_Letter
    {"WB8", utf8_rule_joins_k, "12"sv},                                    // Numeric x Numeric
    {"WB9", utf8_rule_joins_k, "a1"sv},                                    // AHLetter x Numeric
    {"WB10", utf8_rule_joins_k, "1a"sv},                                   // Numeric x AHLetter
    {"WB11", utf8_rule_joins_k, "1,2"sv},                                  // Numeric (MidNum) x Numeric
    {"WB12", utf8_rule_joins_k, "1,2"sv},                                  // Numeric x (MidNum) Numeric
    {"WB13", utf8_rule_joins_k, "\xE3\x82\xA2\xE3\x82\xA2"sv},             // Katakana x Katakana
    {"WB13a", utf8_rule_joins_k, "a_"sv},                                  // (AHLetter|Numeric|Katakana) x ExtendNumLet
    {"WB13b", utf8_rule_joins_k, "_a"sv},                                  // ExtendNumLet x (AHLetter|Numeric|Katakana)
    {"WB15", utf8_rule_joins_k, "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv},     // sot (RI RI)* RI x RI (even parity)
    {"WB16", utf8_rule_joins_k, "\xF0\x9F\x87\xBA\x61\xF0\x9F\x87\xB8"sv}, // [^RI] (RI RI)* RI x RI (parity reset)
    {"WB999", utf8_rule_breaks_k, "a b"sv},                                // Any / Any (default break at the space)
    // Opposite-direction motifs (E1): the same rule firing the other way.
    {"WB6", utf8_rule_breaks_k, "a''b"sv},           // two MidLetters: the bridge fails → break
    {"WB6", utf8_rule_breaks_k, "a\"b"sv},           // Double_Quote is not MidNumLetQ for Latin: break twice
    {"WB11", utf8_rule_breaks_k, "1\"2"sv},          // Double_Quote never bridges numerics either
    {"WB11", utf8_rule_breaks_k, "1,,2"sv},          // two MidNum: numeric bridge fails → break
    {"WB13", utf8_rule_breaks_k, "\xE3\x82\xA2z"sv}, // Katakana then Latin: script change → break
    {"WB15", utf8_rule_breaks_k, "\xF0\x9F\x87\xBA\xF0\x9F\x87\xBA\xF0\x9F\x87\xBA"sv}, // 3 RI: break after the pair
};

/** Every Word_Break rule id the gate requires a motif for (spec-derived checklist). */
inline char const *const utf8_wordbreaks_required_rules[] = {
    "WB3", "WB3a", "WB3b", "WB3c", "WB3d", "WB4",  "WB5",   "WB6",   "WB7",  "WB7a", "WB7b",  "WB7c",
    "WB8", "WB9",  "WB10", "WB11", "WB12", "WB13", "WB13a", "WB13b", "WB15", "WB16", "WB999",
};

/** Known-answer word-break vectors and the deferred-mid goldens for one segmenter. */
inline void check_utf8_wordbreaks_unit_(utf8_segment_backend_t const &backend) {
    check_utf8_segment_unit_("word", backend.finder, span_over(utf8_wordbreaks_unit_cases));
    check_utf8_wordbreaks_deferred_mid_(backend);
}

/** Rule-coverage gate: every WB motif runs, and @p backend agrees with serial at window phases. */
inline void check_utf8_wordbreaks_rules_(utf8_segment_backend_t const &backend) {
    check_utf8_rule_coverage_("word", sz_utf8_wordbreaks_serial, backend.finder, span_over(utf8_wordbreaks_rule_cases),
                              span_over(utf8_wordbreaks_required_rules));
}

/** Malformed-input safety of one word segmenter. */
inline void check_utf8_wordbreaks_safety_(split_mix_generator_t &generator, utf8_segment_backend_t const &backend) {
    utf8_segment_backend_t const backends[] = {backend};
    check_utf8_segment_safety_(generator, "word", span_over(backends));
}

/** Word differential of @p backend against serial over the dense, long-range and seam corpora. */
inline void check_utf8_wordbreaks_equivalence_(split_mix_generator_t &generator,
                                               utf8_segment_backend_t const &backend) {
    utf8_segment_corpora_t const corpora = {"word",
                                            span_over(utf8_wordbreaks_motifs),
                                            &utf8_wordbreaks_dense_runs_,
                                            &utf8_wordbreaks_straddles_,
                                            span_over(utf8_wordbreaks_seam_regressions),
                                            &utf8_wordbreaks_alphabet};
    utf8_segment_backend_t const candidates[] = {backend};
    // The iteration count is this family's share of the suite budget, sized against its siblings.
    check_utf8_segment_equivalence_(generator, sz_utf8_wordbreaks_serial, span_over(candidates), corpora,
                                    scaled_iterations(20));
}

#pragma endregion UTF8 Wordbreaks

#pragma region UTF8 Graphemes

/** Hand-checked UAX-29 grapheme-cluster golden vectors: each source text and its clusters. */
inline utf8_unit_case_t const utf8_graphemes_unit_cases[] = {
    {""sv, {}},
    {"a"sv, {"a"sv}},
    {"abc"sv, {"a"sv, "b"sv, "c"sv}},
    {"a\r\nb"sv, {"a"sv, "\r\n"sv, "b"sv}}, // GB3: CR x LF stay one cluster
    {"e\xCC\x81"sv, {"e\xCC\x81"sv}},       // e + U+0301 combining acute → one cluster (GB9)
    {"\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv, {"\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv}}, // RI pair → one cluster (GB12/13)
    {"\xF0\x9F\x87\xBA\x61\xF0\x9F\x87\xB8"sv,
     {"\xF0\x9F\x87\xBA"sv, "a"sv, "\xF0\x9F\x87\xB8"sv}}, // RI ASCII RI: parity reset
    {"\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9"sv,     // ZWJ joins → one cluster (GB11)
     {"\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9"sv}},
    {"\xEA\xB0\x80"sv, {"\xEA\xB0\x80"sv}}, // Hangul LV syllable → one cluster
    {"\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8"sv,
     {"\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8"sv}}, // Hangul L+V+T jamo → one cluster (GB6/7/8)
    {"\xE0\xA4\x95\xE0\xA5\x8D\xE0\xA4\xB7"sv,
     {"\xE0\xA4\x95\xE0\xA5\x8D\xE0\xA4\xB7"sv}}, // Indic consonant + virama + consonant → one cluster (GB9c InCB)
};

/** UAX-29 grapheme-cluster corner motifs (sprinkled into the random corpus): emoji-ZWJ chains,
 *  VS16, skin-tone modifiers, regional-indicator runs of varying parity, Indic virama clusters,
 *  Hangul jamo combinations, and bare CR/LF shapes. All non-ASCII bytes are `\xHH` escapes. */
inline std::string_view const utf8_graphemes_motifs[] = {
    "\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D" // three-link ZWJ chain
    "\xF0\x9F\x91\xA7"sv,
    "\xF0\x9F\x91\xA9\xE2\x80\x8D"sv,     // dangling trailing ZWJ
    "\xE2\x9C\x8B\xEF\xB8\x8F"sv,         // emoji + VS16 (U+FE0F)
    "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD"sv, // emoji + skin-tone modifier (U+1F3FD)
    "\xF0\x9F\x87\xBA"sv,                 // single regional indicator (run length 1)
    "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv, // regional-indicator run length 2
    "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"    // regional-indicator run length 3 (odd parity)
    "\xF0\x9F\x87\xAB"sv,
    "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8" // regional-indicator run length 5 (odd parity)
    "\xF0\x9F\x87\xAB\xF0\x9F\x87\xB7\xF0\x9F\x87\xA9"sv,
    "\xE0\xA6\x95\xE0\xA7\x8D\xE0\xA6\x95"sv, // Bengali consonant + virama + consonant (U+09CD)
    "\xE0\xB4\x95\xE0\xB5\x8D\xE0\xB4\x95"sv, // Malayalam consonant + virama + consonant (U+0D4D)
    "\xE0\xAE\x95\xE0\xAF\x8D\xE0\xAE\x95"sv, // Tamil consonant + virama + consonant (U+0BCD)
    "\xEA\xB0\x80"sv,                         // Hangul LV syllable
    "\xEC\x95\x8A"sv,                         // Hangul LVT syllable
    "\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8"sv, // Hangul L+V+T jamo combination
    "\r"sv,                                   // CR alone
    "\n"sv,                                   // LF alone
    "\r\r\n"sv,                               // CR CR LF (parity of CR runs)
    "a\xDF\xBF\xE0\xA0\x80z"sv,               // ASCII + U+07FF (2-byte) + U+0800 (3-byte cold) + ASCII: every BMP gate
    "x\xF0\x9F\x98\x80y"sv,                   // ASCII + astral emoji (U+1F600) + ASCII: ASCII and astral gates together
    "\xD0\x90\xF0\x9F\x98\x80"sv,             // Cyrillic (2-byte) + astral emoji: page LUT and astral, no cold cascade
    "\xE0\xA0\x80\xF0\x9F\x98\x80"sv,         // U+0800 (cold 3-byte) + astral emoji: cold cascade and astral together
    "\xDF\xBF\xE0\xA0\x80"sv,                 // page-LUT edge: last 2-byte U+07FF abutting first 3-byte U+0800
};

/** A pictograph ZWJ chain @p link_count deep, every other link followed by VS16 (GB11), into
 *  @p out, cleared first. */
inline void utf8_graphemes_dense_zwj_pictograph_chain_(std::string &out, std::size_t link_count) {
    out.clear();
    static sz_rune_t const pictographs[] = {0x1F468, 0x1F469, 0x1F467, 0x1F466}; // man, woman, girl, boy
    out.append(encoded_rune_(pictographs[0]));
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x200D));                          // ZWJ
        out.append(encoded_rune_(pictographs[(index + 1) & 0x3u])); // next pictograph
        if (index & 1u) out.append(encoded_rune_(0xFE0F));          // VS16 on alternating links
    }
}

/** A base letter and @p link_count combining marks (GB9 Extend run), into @p out, cleared first. */
inline void utf8_graphemes_dense_combining_marks_(std::string &out, std::size_t link_count) {
    out.clear();
    static sz_rune_t const marks[] = {0x0301, 0x0300, 0x0308, 0x0327, 0x0323, // acute, grave, diaeresis, cedilla, dot
                                      0x0651, 0x093C, 0x0E48, 0x1D16E};       // shadda, nukta, Thai mai ek, astral flag
    out.append(encoded_rune_(0x0061));                                        // base 'a'
    for (std::size_t index = 0; index != link_count; ++index) out.append(encoded_rune_(marks[index % 9u]));
}

/** @p link_count emoji with skin-tone modifiers from @p generator (GB9 Extend), into @p out. */
inline void utf8_graphemes_dense_skin_tone_run_(std::string &out, split_mix_generator_t &generator,
                                                std::size_t link_count) {
    out.clear();
    std::uniform_int_distribution<sz_rune_t> modifier(0x1F3FB, 0x1F3FF); // U+1F3FB..U+1F3FF
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x1F44D)); // thumbs up
        out.append(encoded_rune_(modifier(generator)));
    }
}

/** @p link_count Indic consonant+virama links (GB9c InCB Consonant Linker chains), into @p out. */
inline void utf8_graphemes_dense_indic_conjunct_(std::string &out, std::size_t link_count) {
    out.clear();
    out.append(encoded_rune_(0x0915)); // Devanagari KA
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x094D)); // virama (Linker)
        out.append(encoded_rune_(0x0915)); // KA
    }
}

/** @p link_count Hangul L/V/T jamo triples (GB6/7/8 runs), into @p out, cleared first. */
inline void utf8_graphemes_dense_hangul_jamo_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x1100)); // L (Choseong Kiyeok)
        out.append(encoded_rune_(0x1161)); // V (Jungseong A)
        out.append(encoded_rune_(0x11A8)); // T (Jongseong Kiyeok)
    }
}

/** Stream the grapheme family's high-density homogeneous runs, each spanning several 64-byte
 *  windows, to @p sink. */
inline void utf8_graphemes_dense_runs_(split_mix_generator_t &generator, utf8_run_sink_t sink, void *context) {
    std::string scratch;
    std::uniform_int_distribution<std::size_t> wide(60, 220);
    std::uniform_int_distribution<std::size_t> chain(20, 80);
    std::size_t const wide_count = wide(generator);
    std::size_t const chain_count = chain(generator);
    utf8_dense_regional_indicators_(scratch, generator, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_zwj_pictograph_chain_(scratch, chain_count), sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_combining_marks_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_skin_tone_run_(scratch, generator, chain_count), sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_indic_conjunct_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_hangul_jamo_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
}

/** Stream the grapheme family's long-range straddling constructions for @p gap to @p sink. */
inline void utf8_graphemes_straddles_(split_mix_generator_t &generator, std::size_t gap, utf8_run_sink_t sink,
                                      void *context) {
    std::string scratch;
    utf8_dense_regional_indicators_(scratch, generator, gap);
    scratch.append("a"); // ASCII tail forces the GB12/13 parity decision after the long run
    sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_zwj_pictograph_chain_(scratch, gap);
    scratch.append(encoded_rune_(0x0061)); // ASCII break after the chain
    sink(context, scratch.data(), scratch.size());
    utf8_graphemes_dense_indic_conjunct_(scratch, gap);
    scratch.append(encoded_rune_(0x0061)); // ASCII break after the conjunct
    sink(context, scratch.data(), scratch.size());
    // A long RI run, then a ZWJ before a final RI: RI...RI ZWJ RI. The ZWJ does not bridge two RIs
    // (GB11 bridges only Extended_Pictographic), so this must break after the ZWJ - and the ZWJ
    // resets the GB12/13 RI parity. Straddles the 64-byte window so the parity carry and the
    // post-ZWJ break are exercised across the edge.
    utf8_dense_regional_indicators_(scratch, generator, gap);
    scratch.append(encoded_rune_(0x200D));  // ZWJ
    scratch.append(encoded_rune_(0x1F1E6)); // Regional_Indicator after the ZWJ
    scratch.append(encoded_rune_(0x0061));  // ASCII tail
    sink(context, scratch.data(), scratch.size());
}

/** Grapheme-biased snippets: ZWJ sequences, jamo, conjuncts, Arabic/Greek/Cyrillic/Thai marks. */
inline char const *const utf8_graphemes_snippets[] = {
    "\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9",     // woman ZWJ woman (GB11 emoji-ZWJ sequence)
    "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD",                 // thumbs-up + skin-tone modifier (GB9 Extend)
    "e\xCC\x81",                                        // base 'e' + combining acute (GB9)
    "\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8",             // Hangul L+V+T jamo (GB6/7/8)
    "\xE0\xA4\x95\xE0\xA5\x8D\xE0\xA4\xB7",             // Devanagari consonant + virama + consonant (GB9c)
    "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8",                 // regional-indicator pair (GB12/13)
    "\r\n",                                             // CRLF (GB3)
    "abc",                                              // plain ASCII (GB999)
    "\xD8\xA8\xD9\x91\xD9\x8E",                         // Arabic beh + shadda + fatha (stacked Extend marks)
    "\xCE\xB1\xCC\x94\xCC\x81",                         // Greek alpha + rough breathing + acute
    "\xD0\xB8\xCC\x86",                                 // Cyrillic i + combining breve
    "\xE0\xB8\x81\xE0\xB8\xB4\xE0\xB9\x88",             // Thai ko kai + sara i + mai ek
    "\xF0\x9D\x85\x97\xF0\x9D\x85\xA5\xF0\x9D\x85\xAE", // astral notehead + stem (SpacingMark) + flag (Extend)
};

/** Grapheme family alphabet: weights bias toward astral/motif clusters (GB9/9c/11/12/13). */
inline utf8_corpus_alphabet_t const utf8_graphemes_alphabet = {
    span_over(utf8_graphemes_snippets),
    span_over(utf8_default_boundary_codepoints),
    {{35, 15, 25, 20, 5}}, // snippet, boundary, astral, motif, malformed
};

/** One motif per UAX-29 Grapheme_Cluster_Break rule (break or no-break direction). */
inline utf8_rule_case_t const utf8_graphemes_rule_cases[] = {
    {"GB3", utf8_rule_joins_k, "\r\n"sv},                                          // CR x LF (no break)
    {"GB4", utf8_rule_breaks_k, "\na"sv},                                          // (Control|CR|LF) / break after LF
    {"GB5", utf8_rule_breaks_k, "a\n"sv},                                          // / (Control|CR|LF) break before LF
    {"GB6", utf8_rule_joins_k, "\xE1\x84\x80\xE1\x85\xA1"sv},                      // L x (L|V|LV|LVT): Hangul L + V
    {"GB7", utf8_rule_joins_k, "\xEA\xB0\x80\xE1\x85\xA1"sv},                      // (LV|V) x (V|T): Hangul LV + V
    {"GB8", utf8_rule_joins_k, "\xEA\xB0\x81\xE1\x86\xA8"sv},                      // (LVT|T) x T: Hangul LVT + T
    {"GB9", utf8_rule_joins_k, "a\xCC\x81"sv},                                     // x (Extend|ZWJ)
    {"GB9a", utf8_rule_joins_k, "\xE0\xA4\x95\xE0\xA4\xBE"sv},                     // x SpacingMark: consonant + vowel
    {"GB9b", utf8_rule_joins_k, "\xD8\x80" "a"sv},                                 // Prepend x: U+0600 then letter
    {"GB9c", utf8_rule_joins_k, "\xE0\xA4\x95\xE0\xA5\x8D\xE0\xA4\x95"sv},         // Indic conjunct: cons virama cons
    {"GB11", utf8_rule_joins_k, "\xF0\x9F\x98\x80\xE2\x80\x8D\xF0\x9F\x98\x81"sv}, // ExtPict Extend* ZWJ x ExtPict
    {"GB12", utf8_rule_joins_k, "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv},             // sot (RI RI)* RI x RI
    {"GB13", utf8_rule_joins_k, "a\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv},            // [^RI] (RI RI)* RI x RI
    {"GB999", utf8_rule_breaks_k, "ab"sv},                                         // Any / Any (default break)
    // Opposite-direction motifs (E1): the same rule firing the other way.
    {"GB11", utf8_rule_breaks_k, "\xF0\x9F\x98\x80z"sv}, // ExtPict then ASCII: no ZWJ bridge → break
    {"GB12", utf8_rule_breaks_k, "\xF0\x9F\x87\xBA\xF0\x9F\x87\xBA\xF0\x9F\x87\xBA"sv}, // 3 RI: break after the pair
    {"GB6", utf8_rule_breaks_k, "\xE1\x84\x80z"sv}, // Hangul L then ASCII: not L|V|LV|LVT → break
};

/** Every Grapheme_Cluster_Break rule id the gate requires a motif for (spec-derived checklist). */
inline char const *const utf8_graphemes_required_rules[] = {
    "GB3", "GB4", "GB5", "GB6", "GB7", "GB8", "GB9", "GB9a", "GB9b", "GB9c", "GB11", "GB12", "GB13", "GB999",
};

/** Known-answer grapheme-cluster vectors for one segmenter. */
inline void check_utf8_graphemes_unit_(utf8_segment_backend_t const &backend) {
    check_utf8_segment_unit_("grapheme", backend.finder, span_over(utf8_graphemes_unit_cases));

    // A whole window of continuation bytes opens no cluster and leaves the one before it as it was.
    std::string const flag = "\xF0\x9F\x87\xBA"; // U+1F1FA, Regional_Indicator
    check_utf8_segment_lengths_(backend.name, backend.finder, std::string(64, '\x80') + "\xCC\x81", {64, 2});
    check_utf8_segment_lengths_(backend.name, backend.finder, flag + std::string(124, '\x80') + flag, {132});
}

/** Rule-coverage gate: every GB motif runs, and @p backend agrees with serial at window phases. */
inline void check_utf8_graphemes_rules_(utf8_segment_backend_t const &backend) {
    check_utf8_rule_coverage_("grapheme", sz_utf8_graphemes_serial, backend.finder,
                              span_over(utf8_graphemes_rule_cases), span_over(utf8_graphemes_required_rules));
}

/** Malformed-input safety of one grapheme segmenter. */
inline void check_utf8_graphemes_safety_(split_mix_generator_t &generator, utf8_segment_backend_t const &backend) {
    utf8_segment_backend_t const backends[] = {backend};
    check_utf8_segment_safety_(generator, "grapheme", span_over(backends));
}

/** The grapheme differential of @p backend against serial over the dense and long-range corpora. */
inline void check_utf8_graphemes_equivalence_(split_mix_generator_t &generator, utf8_segment_backend_t const &backend) {
    utf8_segment_corpora_t const corpora = {
        "grapheme",
        span_over(utf8_graphemes_motifs),
        &utf8_graphemes_dense_runs_,
        &utf8_graphemes_straddles_,
        {}, // no fixed seam regressions for graphemes
        &utf8_graphemes_alphabet,
    };
    utf8_segment_backend_t const candidates[] = {backend};
    check_utf8_segment_equivalence_(generator, sz_utf8_graphemes_serial, span_over(candidates), corpora,
                                    scaled_iterations(8)); // This family's share of the suite budget
}

#pragma endregion UTF8 Graphemes

#pragma region UTF8 Sentences

/** Hand-checked UAX-29 sentence-break golden vectors: each source text and its sentences. */
inline utf8_unit_case_t const utf8_sentences_unit_cases[] = {
    {""sv, {}},
    {"Hello."sv, {"Hello."sv}},
    {"Hello. World."sv, {"Hello. "sv, "World."sv}},     // terminator + space ends the sentence
    {"Mr. Smith went."sv, {"Mr. "sv, "Smith went."sv}}, // UAX-29 has no abbreviation list: '. ' before uppercase breaks
    {"etc. and so on"sv, {"etc. and so on"sv}},         // SB8: '. ' before a lowercase word does not break
    {"One.\nTwo."sv, {"One.\n"sv, "Two."sv}},           // ParaSep after terminator
    {"A! B? C."sv, {"A! "sv, "B? "sv, "C."sv}},         // multiple terminators
};

/** UAX-29 sentence-break corner motifs (sprinkled into the random corpus): ATerm vs STerm,
 *  terminator + Close + Space + case, paragraph separators after a terminator, SContinue,
 *  abbreviation-like and numeric. */
inline std::string_view const utf8_sentences_motifs[] = {
    // adjacent malformed leads, more in one window than well-formed text can start
    "\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1" //
    "\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1\xE1" //
    " h\xC3\xA0 n\xE1\xBB\x99i. ph\xE1\xBB\x91 ab"sv,
    "End. Next"sv,               // ATerm + space + uppercase (SB break)
    "End! Next"sv,               // STerm + space + uppercase (SB break)
    "End? Next"sv,               // STerm '?' + space + uppercase
    "end. next"sv,               // SB8: '. ' before lowercase does not break
    "(End.) Next"sv,             // terminator + Close ')' + space + uppercase
    "\"End.\" Next"sv,           // terminator + Close '"' + space + uppercase
    "End.\xE2\x80\xA8" "Next"sv, // ParaSep U+2028 after terminator
    "End.\xE2\x80\xA9" "Next"sv, // ParaSep U+2029 after terminator
    "End.\xC2\x85" "Next"sv,     // ParaSep U+0085 NEL after terminator
    "Item, more"sv,              // SContinue ',' continuation
    "Item: more"sv,              // SContinue ':' continuation
    "Mr. Smith"sv,               // abbreviation-like
    "Dr. House"sv,               // abbreviation-like
    "U.S.A. ok"sv,               // dotted acronym
    "3.14 value"sv,              // numeric ATerm (no break)
    // Dense-decode edge motifs for SB5 Extend/Format transparency and cross-window SB8, sprinkled
    // at window seams:
    "End.\xCC\x88 next"sv,      // ATerm + combining mark (Extend, SB5-transparent) before the space
    "End\xCC\x88. Next"sv,      // combining mark on the terminator's preceding letter
    "End.\xE2\x80\x8B Next"sv,  // ATerm + Format (U+200B ZWSP is Format here) transparency
    "A.\xCC\x80\xCC\x80 b"sv,   // ATerm + stacked Extend marks then lowercase (SB8 across transparents)
    "End. \xE2\x80\x8C Next"sv, // ATerm Sp then Format then Upper (SB8 neutral chain)
};

/** ATerm + Close* + Sp* run @p link_count wide, then a Lower (SB8: no break), into @p out. */
inline void utf8_sentences_dense_aterm_sp_lower_(std::string &out, std::size_t link_count) {
    out.clear();
    out.append(encoded_rune_(0x0055));                                                           // 'U' Upper
    out.append(encoded_rune_(0x002E));                                                           // '.' ATerm
    for (std::size_t index = 0; index != link_count; ++index) out.append(encoded_rune_(0x0020)); // Sp run
    out.append(encoded_rune_(0x0061));                                                           // 'a' Lower
}

/** Terminator-dense `A. A. A. ...` repeated @p link_count times, one break each, into @p out. */
inline void utf8_sentences_dense_terminators_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) out.append("A. ");
}

/** Ideographic full stop (U+3002) + Sp run + CJK, repeated @p link_count times (multibyte STerm),
 *  into @p out. */
inline void utf8_sentences_dense_cjk_term_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x4E2D)); // 中
        out.append(encoded_rune_(0x3002)); // 。 ideographic full stop (STerm)
        out.append(encoded_rune_(0x0020)); // Sp
    }
}

/** Stream the sentence family's high-density homogeneous runs (each spans several 64-byte windows)
 *  to @p sink. */
inline void utf8_sentences_dense_runs_(split_mix_generator_t &generator, utf8_run_sink_t sink, void *context) {
    std::string scratch;
    std::size_t const wide_count = std::uniform_int_distribution<std::size_t>(60, 220)(generator);
    utf8_sentences_dense_aterm_sp_lower_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_sentences_dense_terminators_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_sentences_dense_cjk_term_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
}

/** SB8: `Upper ATerm Sp{gap} Lower` — long Sp run before a lowercase keeps one sentence,
 *  into @p out. */
inline void utf8_sentences_straddle_sb8_lower_(std::string &out, std::size_t gap) {
    out.clear();
    out.append(encoded_rune_(0x0055));                                                    // 'U'
    out.append(encoded_rune_(0x002E));                                                    // '.'
    for (std::size_t index = 0; index != gap; ++index) out.append(encoded_rune_(0x0020)); // Sp run across windows
    out.append(encoded_rune_(0x0061));                                                    // 'a' Lower
}

/** SB11: `Upper ATerm Sp{gap} Upper` — same run before an uppercase must break, into @p out. */
inline void utf8_sentences_straddle_sb11_upper_(std::string &out, std::size_t gap) {
    out.clear();
    out.append(encoded_rune_(0x0055));                                                    // 'U'
    out.append(encoded_rune_(0x002E));                                                    // '.'
    for (std::size_t index = 0; index != gap; ++index) out.append(encoded_rune_(0x0020)); // Sp run across windows
    out.append(encoded_rune_(0x0042));                                                    // 'B' Upper
}

/** Stream the sentence family's long-range straddling constructions for @p gap to @p sink. */
inline void utf8_sentences_straddles_(split_mix_generator_t & /*generator*/, std::size_t gap, utf8_run_sink_t sink,
                                      void *context) {
    std::string scratch;
    utf8_sentences_straddle_sb8_lower_(scratch, gap), sink(context, scratch.data(), scratch.size());
    utf8_sentences_straddle_sb11_upper_(scratch, gap), sink(context, scratch.data(), scratch.size());
}

/** Sentence snippets: ATerm/STerm + space + case across scripts, numeric, CJK stop, ParaSep. */
inline char const *const utf8_sentences_snippets[] = {
    "End. Next ",               // ATerm + space + Upper (SB break)
    "end. next ",               // SB8: '. ' before Lower does not break
    "3.14 ",                    // numeric ATerm (no break)
    "Item, ",                   // SContinue ',' continuation
    "\xE4\xB8\xAD\xE3\x80\x82", // CJK ideograph + ideographic full stop (STerm)
    "\xE2\x80\xA8",             // ParaSep U+2028
    "\xCE\x9A\xCE\xB1\xCE\xBB\xCE\xAC\xCD\xBE \xCE\x9D\xCE\xB1\xCE\xB9 ", // Greek question mark U+037E + Upper
    "\xD9\x85\xD8\xB1\xDB\x94 \xD9\x85\xD8\xB1\xD8\x9F Yes. ",            // Arabic U+06D4 / U+061F, RTL then LTR
    "\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA5\xA4 \xD0\x94\xD0\xB0. ",            // Devanagari danda U+0964 + Cyrillic
};

/** Sentence alphabet, biased toward family snippets and motifs (SB6/7/8/8a/9/10/11). */
inline utf8_corpus_alphabet_t const utf8_sentences_alphabet = {
    span_over(utf8_sentences_snippets),
    span_over(utf8_default_boundary_codepoints),
    {{45, 15, 5, 30, 5}}, // snippet, boundary, astral, motif, malformed
};

/** One motif per UAX-29 Sentence_Break rule, tagged with the break or no-break it demonstrates. */
inline utf8_rule_case_t const utf8_sentences_rule_cases[] = {
    {"SB3", utf8_rule_joins_k, "\r\n"sv},      // CR x LF (no break)
    {"SB4", utf8_rule_breaks_k, "a\nb"sv},     // (Sep|CR|LF) / break after LF
    {"SB5", utf8_rule_joins_k, "a\xCC\x81"sv}, // X (Extend|Format)* absorbed (no break)
    {"SB6", utf8_rule_joins_k, "3.4"sv},       // ATerm x Numeric (no break)
    {"SB7", utf8_rule_joins_k, "A.B"sv},       // (Upper|Lower) ATerm x Upper (no break)
    {"SB8", utf8_rule_joins_k, "A. a"sv},      // ATerm Close* Sp* x (not stop)* Lower (no break)
    {"SB8a", utf8_rule_joins_k, "a.,"sv},      // (STerm|ATerm) Close* Sp* x (SContinue|STerm|ATerm) (no break)
    {"SB9", utf8_rule_joins_k, "a.)"sv},       // (STerm|ATerm) Close* x (Close|Sp|Sep|CR|LF) (no break)
    {"SB10", utf8_rule_joins_k, "a. "sv},      // (STerm|ATerm) Close* Sp* x (Sp|Sep|CR|LF) (no break)
    {"SB11", utf8_rule_breaks_k, "A. B"sv},    // (STerm|ATerm) Close* Sp* / break before the next sentence
    {"SB998", utf8_rule_joins_k, "ab"sv},      // Any x Any (no break by default)
    // Opposite-direction motifs (E1): the same rule firing the other way.
    {"SB998", utf8_rule_breaks_k, "ab cd"sv}, // default no-break interior, but the terminator-less run still varies
    {"SB5", utf8_rule_joins_k, "a\xE2\x80\x8B"sv}, // Format (U+200B ZWSP) transparency absorbed (no break)
};

/** Every Sentence_Break rule id the gate requires a motif for (spec-derived checklist). */
inline char const *const utf8_sentences_required_rules[] = {
    "SB3", "SB4", "SB5", "SB6", "SB7", "SB8", "SB8a", "SB9", "SB10", "SB11", "SB998",
};

/** Known-answer sentence-break vectors for one segmenter. */
inline void check_utf8_sentences_unit_(utf8_segment_backend_t const &backend) {
    check_utf8_segment_unit_("sentence", backend.finder, span_over(utf8_sentences_unit_cases));

    std::string const strays(70, '\x80'), letters(60, 'a');
    std::string marks;
    for (int mark = 0; mark != 20; ++mark) marks += "\xE0\xB8\xB1";             // U+0E31, Sentence_Break=Extend
    std::string const music = "\xF0\x9F\x8E\xB5", deseret = "\xF0\x90\x90\x80"; // Other and Upper

    // SB7 looks two characters back, past a window that holds the full stop alone.
    check_utf8_segment_lengths_(backend.name, backend.finder, letters + music + "." + marks + deseret, {125, 4});
    // A window of continuation bytes keeps the full stop's context open.
    check_utf8_segment_lengths_(backend.name, backend.finder, "." + strays + strays + "A", {141, 1});
    // A break deferred past the window sits at its first character, not at its first byte.
    check_utf8_segment_lengths_(backend.name, backend.finder, "." + strays + std::string(60, '%') + "A", {71, 61});
}

/** Rule-coverage gate: every SB motif runs, and @p backend agrees with serial at window phases. */
inline void check_utf8_sentences_rules_(utf8_segment_backend_t const &backend) {
    check_utf8_rule_coverage_("sentence", sz_utf8_sentences_serial, backend.finder,
                              span_over(utf8_sentences_rule_cases), span_over(utf8_sentences_required_rules));
}

/** Malformed-input safety of one sentence segmenter. */
inline void check_utf8_sentences_safety_(split_mix_generator_t &generator, utf8_segment_backend_t const &backend) {
    utf8_segment_backend_t const backends[] = {backend};
    check_utf8_segment_safety_(generator, "sentence", span_over(backends));
}

/** The sentence differential of @p backend against serial over the dense and long-range corpora. */
inline void check_utf8_sentences_equivalence_(split_mix_generator_t &generator, utf8_segment_backend_t const &backend) {
    utf8_segment_corpora_t const corpora = {
        "sentence", span_over(utf8_sentences_motifs), &utf8_sentences_dense_runs_, &utf8_sentences_straddles_,
        {},         &utf8_sentences_alphabet};
    utf8_segment_backend_t const candidates[] = {backend};
    check_utf8_segment_equivalence_(generator, sz_utf8_sentences_serial, span_over(candidates), corpora,
                                    scaled_iterations(90)); // This family's share of the suite budget
}

#pragma endregion UTF8 Sentences

#pragma region UTF8 Linebreaks

/** Hand-checked UAX-14 line-break golden vectors: each source text and its expected lines. */
inline utf8_unit_case_t const utf8_linebreaks_unit_cases[] = {
    {""sv, {}},
    {"hello world"sv, {"hello "sv, "world"sv}},          // soft wrap after the space
    {"a\nb"sv, {"a\n"sv, "b"sv}},                        // LF hard break
    {"a\r\nb"sv, {"a\r\n"sv, "b"sv}},                    // CRLF hard break, one segment
    {"a\xE2\x80\xA8" "b"sv, {"a\xE2\x80\xA8"sv, "b"sv}}, // U+2028 LINE SEPARATOR
    {"a\xE2\x80\xA9" "b"sv, {"a\xE2\x80\xA9"sv, "b"sv}}, // U+2029 PARAGRAPH SEPARATOR
};

/** UAX-14 line-break corner motifs for the random corpus: mandatory breaks, OP/CL, HY, GL, NU. */
inline std::string_view const utf8_linebreaks_motifs[] = {
    "a\nb"sv,              // LF mandatory break
    "a\rb"sv,              // CR mandatory break
    "a\r\nb"sv,            // CRLF mandatory break (one segment)
    "a\xE2\x80\xA8" "b"sv, // U+2028 LINE SEPARATOR mandatory
    "a\xE2\x80\xA9" "b"sv, // U+2029 PARAGRAPH SEPARATOR mandatory
    "a\xC2\x85" "b"sv,     // U+0085 NEL mandatory
    "a\xE2\x80\x8D" "b"sv, // ZWJ (U+200D) adjacency
    "(word"sv,             // OP open-punctuation before
    "word)"sv,             // CL close-punctuation after
    "co-op"sv,             // HY hyphen
    "a\xC2\xA0" "b"sv,     // GL glue NBSP (U+00A0)
    "a b"sv,               // BA break-after space
    "word!"sv,             // EX exclamation
    "\"word\""sv,          // QU quotation
    "a:b"sv,               // IS infix separator
    "12345"sv,             // NU numbers
    "$50"sv,               // PR prefix
    "3,000"sv,             // numeric grouping comma
    // Regression motifs for fuzzer-found icelake-vs-serial divergences, sprinkled at window-edge
    // offsets so the cross-window carry is exercised:
    "\xD7\x90-a"sv,                   // LB21a: HL (U+05D0) HY x AL -- no break before the AL, incl. when HL carries
    "\xD7\x90\xE2\x80\x90" "a"sv,     // LB21a with HH (U+2010) instead of HY
    "\xE3\x80\xAF\xE2\x80\x98" "a"sv, // LB10/LB19: lone CM (U+302F, East-Asian) then Pi quote (U+2018) -- side bits cleared
    "\xCC\x88\xE2\x80\x9C"sv,         // lone combining diaeresis (U+0308) then QU (U+201C)
};

/** Mandatory-break-dense line run cycling CRLF/U+2028/U+2029/U+000B, @p link_count cycles (LB4/5),
 *  into @p out. */
inline void utf8_linebreaks_dense_mandatory_breaks_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) {
        out.append(encoded_rune_(0x0061)); // 'a'
        switch (index & 0x3u) {
        case 0: out.append("\r\n"); break;                 // CRLF
        case 1: out.append(encoded_rune_(0x2028)); break;  // LINE SEPARATOR
        case 2: out.append(encoded_rune_(0x2029)); break;  // PARAGRAPH SEPARATOR
        default: out.append(encoded_rune_(0x000B)); break; // vertical tab (BK)
        }
    }
}

/** OP/CL/QU/HY/BA/GL nesting cycled @p link_count times (LB13/14/15/18 adjacency), into @p out. */
inline void utf8_linebreaks_dense_nesting_(std::string &out, std::size_t link_count) {
    out.clear();
    static char const *const cycle[] = {"(", "word", ")", "\"", "-", " ", "\xC2\xA0"}; // OP CL QU HY BA SP GL(NBSP)
    for (std::size_t index = 0; index != link_count; ++index) out.append(cycle[index % 7u]);
}

/** Numeric @c NU runs interleaved with IS (`.`) and SY (`/`), @p link_count groups (LB25 numbers),
 *  into @p out. */
inline void utf8_linebreaks_dense_numeric_(std::string &out, std::size_t link_count) {
    out.clear();
    for (std::size_t index = 0; index != link_count; ++index) out.append("1.234/56 ");
}

/** Stream the linewrap family's high-density homogeneous runs (each spans several 64-byte windows)
 *  to @p sink. */
inline void utf8_linebreaks_dense_runs_(split_mix_generator_t &generator, utf8_run_sink_t sink, void *context) {
    std::string scratch;
    std::size_t const wide_count = std::uniform_int_distribution<std::size_t>(60, 220)(generator);
    utf8_linebreaks_dense_mandatory_breaks_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_linebreaks_dense_nesting_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
    utf8_linebreaks_dense_numeric_(scratch, wide_count), sink(context, scratch.data(), scratch.size());
}

/** Stream the linewrap family's long-range straddling constructions for @p gap to @p sink. */
inline void utf8_linebreaks_straddles_(split_mix_generator_t & /*generator*/, std::size_t gap, utf8_run_sink_t sink,
                                       void *context) {
    std::string scratch;
    utf8_linebreaks_dense_mandatory_breaks_(scratch, gap), sink(context, scratch.data(), scratch.size());
    utf8_linebreaks_dense_nesting_(scratch, gap), sink(context, scratch.data(), scratch.size());
}

/** Linewrap-biased snippets: mandatory breaks, separators, NBSP/GL, nesting, hyphen, numeric. */
inline char const *const utf8_linebreaks_snippets[] = {
    "a\r\nb",        // mandatory break (CRLF)
    "a\x0C" "b",     // mandatory break (form feed, BK)
    "\xE2\x80\xA8",  // U+2028 LINE SEPARATOR
    "\xE2\x80\xA9",  // U+2029 PARAGRAPH SEPARATOR
    "a\xC2\xA0" "b", // GL glue NBSP (U+00A0)
    "(a)",           // OP/CL nesting
    "\"x\"",         // QU quotes
    "a-b",           // HY hyphen
    "1,234.5 ",      // numeric grouping
    "\xD7\x90-a",    // Hebrew letter + hyphen (LB21a)
    "\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\x8C\xC2\xA0\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85 abc", // Arabic IS+GL, RTL/LTR
    "\xE6\x97\xA5\xE6\x9C\xAC\xE3\x80\x81\xEF\xBC\x88\xE8\xAA\x9E\xEF\xBC\x89", // U+3001 CL, U+FF08/U+FF09 OP/CL
    "\xC2\xAB\xD0\x9C\xD0\xB8\xD1\x80\xC2\xBB\xCE\x91",                         // Cyrillic in guillemets (QU) + Greek
};

/** Linewrap alphabet, biased toward family snippets and motifs (LB mandatory/GL/HY/NU/nesting). */
inline utf8_corpus_alphabet_t const utf8_linebreaks_alphabet = {
    span_over(utf8_linebreaks_snippets),
    span_over(utf8_default_boundary_codepoints),
    {{45, 15, 5, 30, 5}}, // snippet, boundary, astral, motif, malformed
};

/** One motif per UAX-14 Line_Break rule, tagged with the direction it demonstrates. Rules with
 *  both senses also carry an opposite-direction motif, since the gate compares serial against
 *  each capability on every motif. */
inline utf8_rule_case_t const utf8_linebreaks_rule_cases[] = {
    {"LB4", utf8_rule_breaks_k, "a\x0C" "b"sv},                             // BK ! (mandatory break after FF)
    {"LB5", utf8_rule_breaks_k, "a\r\nb"sv},                                // CR x LF, then LF ! (CRLF, break)
    {"LB6", utf8_rule_joins_k, "a\x0C"sv},                                  // x (BK|CR|LF|NL): no break before HB
    {"LB7", utf8_rule_joins_k, "a b"sv},                                    // x SP / x ZW: no break before space
    {"LB8", utf8_rule_breaks_k, "a\xE2\x80\x8B" "b"sv},                     // ZW SP* / break after ZWSP
    {"LB8a", utf8_rule_joins_k, "a\xE2\x80\x8D\xF0\x9F\x98\x80"sv},         // ZWJ x (no break)
    {"LB9", utf8_rule_joins_k, "a\xCC\x81"sv},                              // treat X CM* as X
    {"LB10", utf8_rule_joins_k, "\xCC\x81" "a"sv},                          // lone CM → AL
    {"LB11", utf8_rule_joins_k, "a\xE2\x81\xA0" "b"sv},                     // x WJ / WJ x (Word Joiner, no break)
    {"LB12", utf8_rule_joins_k, "\xC2\xA0" "a"sv},                          // GL x (no break after NBSP)
    {"LB12a", utf8_rule_joins_k, "a\xC2\xA0"sv},                            // [^SP BA HY] x GL
    {"LB13", utf8_rule_joins_k, "a)"sv},                                    // x CL/CP/EX/SY (no break before `)`)
    {"LB14", utf8_rule_joins_k, "(a"sv},                                    // OP SP* x (no break after OP)
    {"LB15a", utf8_rule_joins_k, "\xE2\x80\x9C" "a"sv},                     // (sot|...) [QU & Pi] SP* x (no break)
    {"LB15b", utf8_rule_joins_k, "a\xE2\x80\x9D"sv},                        // x [QU & Pf] (no break before close)
    {"LB16", utf8_rule_joins_k, ")\xE3\x82\xA1"sv},                         // (CL|CP) SP* x NS (no break)
    {"LB17", utf8_rule_joins_k, "\xE2\x80\x94\xE2\x80\x94"sv},              // B2 SP* B2 (no break between dashes)
    {"LB18", utf8_rule_breaks_k, "a b"sv},                                  // SP / break after space
    {"LB19", utf8_rule_joins_k, "a\"b"sv},                                  // x QU / QU x (no break around quote)
    {"LB20", utf8_rule_breaks_k, "a\xEF\xBF\xBC" "b"sv},                    // / CB ; CB / (break around U+FFFC)
    {"LB20a", utf8_rule_joins_k, "-a"sv},                                   // (sot|...) (HY|HH) x AL (no break)
    {"LB21", utf8_rule_joins_k, "a-b"sv},                                   // x BA/HY/HH/NS, BB x (no break)
    {"LB21a", utf8_rule_joins_k, "\xD7\x90-a"sv},                           // HL (HY|HH) x [^HL] (no break)
    {"LB21b", utf8_rule_joins_k, "/\xD7\x90"sv},                            // SY x HL (no break)
    {"LB22", utf8_rule_joins_k, "a\xE2\x80\xA6"sv},                         // x IN (no break before ellipsis)
    {"LB23", utf8_rule_joins_k, "a1"sv},                                    // (AL|HL) x NU / NU x (AL|HL)
    {"LB23a", utf8_rule_joins_k, "$\xE4\xB8\xAD"sv},                        // PR x (ID|EB|EM)
    {"LB24", utf8_rule_joins_k, "$a"sv},                                    // (PR|PO) x (AL|HL) / (AL|HL) x ...
    {"LB25", utf8_rule_joins_k, "1,5"sv},                                   // numeric clusters (no break inside)
    {"LB26", utf8_rule_joins_k, "\xE1\x84\x80\xE1\x85\xA1"sv},              // Hangul L x V (no break)
    {"LB27", utf8_rule_joins_k, "\xEA\xB0\x80\xE1\x86\xA8"sv},              // Hangul (H2 x T) continuation
    {"LB28", utf8_rule_joins_k, "ab"sv},                                    // AL x AL (no break)
    {"LB28a", utf8_rule_joins_k, "\xE0\xA4\x95\xE0\xA5\x8D\xE0\xA4\x95"sv}, // Brahmic aksara (C virama C)
    {"LB29", utf8_rule_joins_k, ".a"sv},                                    // IS x (AL|HL) (no break)
    {"LB30", utf8_rule_joins_k, "a("sv},                                    // (AL|HL|NU) x OP[^EAW] (no break)
    {"LB30a", utf8_rule_joins_k, "\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8"sv},     // RI RI (even-parity pair, no break)
    {"LB30b", utf8_rule_joins_k, "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBB"sv},     // EB x EM (base + modifier, no break)
    {"LB31", utf8_rule_breaks_k, "\xE4\xB8\xAD\xE4\xB8\xAD"sv},             // break everywhere else (ideographs)
    // Opposite-direction motifs (E1): the same rule firing the other way.
    {"LB28", utf8_rule_breaks_k, "a b"sv}, // AL SP AL → break at the space
    {"LB25", utf8_rule_breaks_k, "1 2"sv}, // numerals split by space → break
    {"LB30a", utf8_rule_breaks_k, "\xF0\x9F\x87\xBA\xF0\x9F\x87\xBA\xF0\x9F\x87\xBA"sv}, // 3 RI → break
};

/** Every Line_Break rule id the gate requires a motif for (spec-derived checklist). */
inline char const *const utf8_linebreaks_required_rules[] = {
    "LB4",   "LB5",   "LB6",  "LB7",  "LB8",  "LB8a", "LB9",   "LB10",  "LB11", "LB12",  "LB12a", "LB13", "LB14",
    "LB15a", "LB15b", "LB16", "LB17", "LB18", "LB19", "LB20",  "LB20a", "LB21", "LB21a", "LB21b", "LB22", "LB23",
    "LB23a", "LB24",  "LB25", "LB26", "LB27", "LB28", "LB28a", "LB29",  "LB30", "LB30a", "LB30b", "LB31",
};

/** Known-answer line-break vectors for one segmenter. */
inline void check_utf8_linebreaks_unit_(utf8_segment_backend_t const &backend) {
    check_utf8_segment_unit_("linewrap", backend.finder, span_over(utf8_linebreaks_unit_cases));

    std::string marks; // 80 bytes of U+0301, Line_Break=CM, so what follows them is a window away
    for (int mark = 0; mark != 40; ++mark) marks += "\xCC\x81";
    std::string const ideograph = "\xE4\xB8\xAD", opening = "\xE2\x80\x9C", closing = "\xC2\xBB";
    std::string const aksara = "\xE1\xAC\x85", virama = "\xE1\xAF\xB2"; // U+1B05 and U+1BF2, AK and VF

    struct {
        std::string text;
        std::vector<sz_size_t> lengths;
    } const goldens[] = {
        // LB9
        {ideograph + marks, {83}},
        // LB18
        {std::string(63, ' ') + "(\xCC\x81", {63, 3}},
        // LB15b, and from here on both verdicts of a rule that looks past the marks
        {"a " + closing + marks + ") " + closing + marks + "a", {86, 83}},
        // LB15c
        {"a ." + marks + "a ." + marks + "1", {85, 82}},
        // LB19a
        {ideograph + opening + marks + "a" + ideograph + opening + marks + ideograph, {87, 3, 86}},
        // LB25
        {"$(" + marks + "1$(" + marks + "a", {84, 82}},
        // LB25 past an IS
        {"$(" + marks + "." + marks + "1$(" + marks + "." + marks + "a", {165, 163}},
        // LB28a
        {aksara + aksara + marks + virama + aksara + aksara + marks + "a", {89, 3, 83, 1}},
    };
    for (auto const &golden : goldens)
        check_utf8_segment_lengths_(backend.name, backend.finder, golden.text, golden.lengths);
}

/** Rule-coverage gate: every LB motif runs, and @p backend agrees with serial at window phases. */
inline void check_utf8_linebreaks_rules_(utf8_segment_backend_t const &backend) {
    check_utf8_rule_coverage_("linewrap", sz_utf8_linebreaks_serial, backend.finder,
                              span_over(utf8_linebreaks_rule_cases), span_over(utf8_linebreaks_required_rules));
}

/** Malformed-input safety of one line segmenter. */
inline void check_utf8_linebreaks_safety_(split_mix_generator_t &generator, utf8_segment_backend_t const &backend) {
    utf8_segment_backend_t const backends[] = {backend};
    check_utf8_segment_safety_(generator, "linewrap", span_over(backends));
}

/** The line differential of @p backend against serial over the dense and long-range corpora. */
inline void check_utf8_linebreaks_equivalence_(split_mix_generator_t &generator,
                                               utf8_segment_backend_t const &backend) {
    utf8_segment_corpora_t const corpora = {
        "linewrap", span_over(utf8_linebreaks_motifs), &utf8_linebreaks_dense_runs_, &utf8_linebreaks_straddles_,
        {},         &utf8_linebreaks_alphabet};
    utf8_segment_backend_t const candidates[] = {backend};
    check_utf8_segment_equivalence_(generator, sz_utf8_linebreaks_serial, span_over(candidates), corpora,
                                    scaled_iterations(25)); // This family's share of the suite budget
}

#pragma endregion UTF8 Linebreaks

#pragma region UTF8 Normalization

/** One backend's normalizer and normalization-violation finder, taken by pointer. */
struct utf8_normalize_kernels_t {
    sz_kernel_utf8_normalize_t normalize;
    sz_kernel_utf8_find_denormalized_t find_denormalized;
};

/** Holds @p normalize to known answers for an "a" under 31 to 40 marks, each of a class of its own,
 *  and under up to 70,000 marks of the first four, which a stray byte ends. Canonical order sorts
 *  them by the classes beside them, however many a kernel buffers, and the first U+0323 and U+0302
 *  then compose with the "a" into U+1EAD. */
template <typename normalize_type_>
inline void check_utf8_normalize_long_runs_(normalize_type_ const &normalize) {
    struct mark_t {
        char const *bytes;
        std::size_t combining_class;
    };
    static constexpr mark_t marks[40] = {
        {"\xCC\x82", 230},     {"\xCC\xA3", 220},     {"\xCC\xA7", 202},     {"\xCC\xB4", 1},  {"\xCC\x95", 232},
        {"\xD9\x91", 33},      {"\xD6\xB2", 12},      {"\xE0\xBD\xB1", 129}, {"\xD9\x8E", 30}, {"\xE0\xB9\x88", 107},
        {"\xD9\x92", 34},      {"\xD9\x8C", 28},      {"\xCC\x9B", 216},     {"\xD6\xBB", 20}, {"\xD6\xBC", 21},
        {"\xD9\x8D", 29},      {"\xD6\xB5", 15},      {"\xD6\xB1", 11},      {"\xD6\xB9", 19}, {"\xE0\xBD\xB4", 132},
        {"\xCD\x9C", 233},     {"\xE0\xBB\x88", 122}, {"\xD9\x90", 32},      {"\xD6\xBF", 23}, {"\xE0\xB8\xB8", 103},
        {"\xD6\xB0", 10},      {"\xE0\xBA\xB8", 118}, {"\xD6\xB3", 13},      {"\xD6\xB6", 16}, {"\xDC\x91", 36},
        {"\xD6\xBD", 22},      {"\xD9\x8F", 31},      {"\xD7\x82", 25},      {"\xD7\x81", 24}, {"\xD9\xB0", 35},
        {"\xE0\xBD\xB2", 130}, {"\xD6\xB7", 17},      {"\xD9\x8B", 27},      {"\xD6\xB4", 14}, {"\xD6\xB8", 18}};
    for (std::size_t const count : {31, 32, 33, 40, 255, 256, 257, 300, 70000}) {
        std::string source = "a", decomposed = "a", composed = "\xE1\xBA\xAD", runs[256];
        for (std::size_t index = 0; index != count; ++index) {
            mark_t const &mark = marks[index % (count > 40 ? 4 : 40)];
            source += mark.bytes, runs[mark.combining_class] += mark.bytes;
        }
        for (std::string const &run : runs) decomposed += run;
        runs[220].erase(0, 2), runs[230].erase(0, 2);
        for (std::string const &run : runs) composed += run;
        source += '\x80', decomposed += '\x80', composed += '\x80';
        for (sz_normal_form_t const form : normal_forms_) {
            bool const composes = form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k;
            std::string output(sz_utf8_normalize_target_capacity(source.size(), form), '\0');
            output.resize(kernel_result<sz_size_t>(normalize, source.data(), source.size(), form, output.data()));
            expect_true(output == (composes ? composed : decomposed), "{} marks, form {}", count, int(form));
        }
    }
}

/** Holds @p normalize to known answers for 1 MB of decomposed Vietnamese, the first sentence of the
 *  Universal Declaration of Human Rights over and over. */
template <typename normalize_type_>
inline void check_utf8_normalize_vietnamese_(normalize_type_ const &normalize) {
    char const decomposed[] =                                                                   //
        "Ta\u0302\u0301t ca\u0309 mo\u0323i ngu\u031Bo\u031B\u0300i sinh ra "                   //
        "\u0111e\u0302\u0300u \u0111u\u031Bo\u031B\u0323c tu\u031B\u0323 do "                   //
        "va\u0300 bi\u0300nh \u0111a\u0306\u0309ng ve\u0302\u0300 nha\u0302n pha\u0302\u0309m " //
        "va\u0300 quye\u0302\u0300n lo\u031B\u0323i. ";
    char const composed[] =                                                                               //
        "T\u1EA5t c\u1EA3 m\u1ECDi ng\u01B0\u1EDDi sinh ra \u0111\u1EC1u \u0111\u01B0\u1EE3c t\u1EF1 do " //
        "v\u00E0 b\u00ECnh \u0111\u1EB3ng v\u1EC1 nh\u00E2n ph\u1EA9m v\u00E0 quy\u1EC1n l\u1EE3i. ";
    std::size_t const repeats = 7600;
    std::string const source = repeat(decomposed, repeats);
    std::string folded = composed;
    folded[0] = 't';
    for (sz_normal_form_t const form : normal_forms_) {
        bool const composes = form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k;
        std::string const sentence = form == sz_normal_form_nfkc_casefold_k ? folded : composes ? composed : decomposed;
        std::string output(sz_utf8_normalize_target_capacity(source.size(), form), '\0');
        output.resize(kernel_result<sz_size_t>(normalize, source.data(), source.size(), form, output.data()));
        expect_true(output == repeat(sentence, repeats), "1 MB of Vietnamese, form {}", int(form));
    }
}

/**
 *  @brief Known answers for one normalization backend on a hand-verifiable input.
 *
 *  "café" with a precomposed é (U+00E9) is already NFC but breaks NFD, where é decomposes into
 *  e + U+0301: NFC normalization is a no-op, and NFD expands it to 6 bytes.
 */
inline void check_utf8_normalize_unit_(utf8_normalize_kernels_t kernels) {
    char const cafe_nfc[] = "caf\xC3\xA9"; // U+00E9 (precomposed é), 5 bytes
    sz_size_t const cafe_length = (sz_size_t)(sizeof(cafe_nfc) - 1);
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_denormalized, cafe_nfc, cafe_length, sz_normal_form_nfc_k),
                 STRINGZILLA_NULL_CHAR);
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_denormalized, cafe_nfc, cafe_length, sz_normal_form_nfd_k),
                 (sz_cptr_t)cafe_nfc + 3);
    char const cafe_nfd[] = "cafe\xCC\x81"; // U+0301 (combining acute), 6 bytes
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_denormalized, cafe_nfd, (sz_size_t)(sizeof(cafe_nfd) - 1),
                                          sz_normal_form_nfc_k),
                 (sz_cptr_t)cafe_nfd + 4);
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_denormalized, cafe_nfd, (sz_size_t)(sizeof(cafe_nfd) - 1),
                                          sz_normal_form_nfkc_casefold_k),
                 (sz_cptr_t)cafe_nfd + 4);
    char const misordered[] = "a\xCC\x81\xCC\xA3"; // U+0301 of class 230 ahead of U+0323 of class 220
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_denormalized, misordered, (sz_size_t)(sizeof(misordered) - 1),
                                          sz_normal_form_nfd_k),
                 (sz_cptr_t)misordered + 3);

    char norm_buffer[64];
    sz_size_t const nfc_length = kernel_result<sz_size_t>(kernels.normalize, cafe_nfc, cafe_length,
                                                          sz_normal_form_nfc_k, norm_buffer);
    expect_true(nfc_length == cafe_length && std::memcmp(norm_buffer, cafe_nfc, cafe_length) == 0);
    sz_size_t const nfd_length = kernel_result<sz_size_t>(kernels.normalize, cafe_nfc, cafe_length,
                                                          sz_normal_form_nfd_k, norm_buffer);
    expect_equal(nfd_length, 6u); // "caf" + 'e' + U+0301 (2-byte combining acute)

    check_utf8_normalize_long_runs_(kernels.normalize);
    check_utf8_normalize_vietnamese_(kernels.normalize);
    // The last mark, of class 220, belongs before the 255 of class 230, which are in order alone.
    std::string const late = "a" + repeat("\xCC\x81", 255) + "\xCC\xA3";
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_denormalized, late.data(), late.size(), sz_normal_form_nfd_k),
                 late.data() + late.size() - 2);
    expect_equal(
        kernel_result<sz_cptr_t>(kernels.find_denormalized, late.data(), late.size() - 2, sz_normal_form_nfd_k),
        STRINGZILLA_NULL_CHAR);
}

/**
 *  @brief Holds one normalization backend to the serial one over every assigned codepoint.
 *
 *  Encodes every assigned Unicode codepoint, shuffles the order, and normalizes the full corpus
 *  under all four normal forms, so the comparison stresses canonical ordering, every
 *  decomposition/composition path, and SIMD-block straddles. Below a multiplier of 1.0 the
 *  codepoint space is strided, not truncated, so the astral planes stay reachable on a cheap run.
 *  The normalizer may stage device buffers while retaining the same callable interface.
 */
template <typename normalize_type_>
inline void check_utf8_normalized_text_equivalence_(split_mix_generator_t &generator,
                                                    normalize_type_ const &normalize) {
    std::size_t const codepoint_stride = sweep_stride(test_run.settings.scale / 10);
    std::vector<sz_rune_t> all_runes;
    all_runes.reserve(0x110000 / codepoint_stride);
    for (sz_rune_t codepoint = 0; codepoint <= 0x10FFFF; codepoint += (sz_rune_t)codepoint_stride) {
        if (codepoint >= 0xD800 && codepoint <= 0xDFFF) continue; // skip surrogates
        all_runes.push_back(codepoint);
    }

    std::vector<char> input_buffer(all_runes.size() * 4);
    std::vector<char> output_reference(input_buffer.size() * 4 + 64); // decomposition can expand
    std::vector<char> output_candidate(input_buffer.size() * 4 + 64);
    static sz_normal_form_t const norm_forms[4] = {sz_normal_form_nfd_k, sz_normal_form_nfc_k, sz_normal_form_nfkd_k,
                                                   sz_normal_form_nfkc_k};

    std::size_t const iterations = scaled_iterations(3);
    for (std::size_t iteration = 0; iteration != iterations; ++iteration) {
        if (iteration > 0) std::shuffle(all_runes.begin(), all_runes.end(), generator);
        char *write_cursor = input_buffer.data();
        for (sz_rune_t codepoint : all_runes) write_cursor += sz_rune_encode(codepoint, (sz_u8_t *)write_cursor);
        sz_size_t input_length = (sz_size_t)(write_cursor - input_buffer.data());

        for (sz_normal_form_t normal_form : norm_forms) {
            sz_size_t reference_length = kernel_result<sz_size_t>(sz_utf8_normalize_serial, input_buffer.data(),
                                                                  input_length, normal_form, output_reference.data());
            sz_size_t candidate_length = kernel_result<sz_size_t>(normalize, input_buffer.data(), input_length,
                                                                  normal_form, output_candidate.data());
            if (reference_length != candidate_length ||
                std::memcmp(output_reference.data(), output_candidate.data(), reference_length) != 0) {
                fmt::println(stderr,
                             "normalize mismatch (form={}, iteration={}): reference_length={} candidate_length={}",
                             (int)normal_form, iteration, (size_t)reference_length, (size_t)candidate_length);
                expect_true(false);
            }
        }
    }
}

/** Checks normalization and quick-check results on the same generated inputs. */
template <typename kernels_type_>
inline void check_utf8_normalize_equivalence_(split_mix_generator_t &generator, kernels_type_ const &candidate) {
    check_utf8_normalized_text_equivalence_(generator, [&](sz_cptr_t input, sz_size_t length, sz_normal_form_t form,
                                                           sz_ptr_t output, sz_size_t *written, sz_stream_t stream) {
        sz_cptr_t const reference = kernel_result<sz_cptr_t>(sz_utf8_find_denormalized_serial, input, length, form);
        sz_cptr_t const produced = kernel_result<sz_cptr_t>(candidate.find_denormalized, input, length, form);
        if (reference != produced) {
            fmt::println(stderr, "normalize violation mismatch (form={})", (int)form);
            expect_true(false);
        }
        return candidate.normalize(input, length, form, output, written, stream);
    });
}

/**
 *  @brief Drives a backend's normalization-violation finder and normalizer through malformed bytes.
 *
 *  The violation finder is bounds-safe on arbitrary bytes, so it faces the full malformed battery:
 *  the only requirements are that it survives and that any returned violation pointer stays inside
 *  `[text, text + length]`. The normalizer instead documents a valid-UTF-8 precondition (the
 *  decoder "performs no validity checks") and asserts internally on garbage, so it only faces the
 *  @c sz_utf8_find_malformed subset of the same adversarial shapes - its output must stay within
 *  @c sz_utf8_normalize_target_capacity, and @c with_guarded_buffer_ brackets the destination with
 *  canaries and asserts they survive, like @c check_utf8_uncased_safety_.
 */
inline void check_utf8_normalize_safety_(split_mix_generator_t &generator, utf8_normalize_kernels_t kernels) {

    auto check = [&](char const *input, std::size_t input_length) {
        // The bounds-safe violation finder only has to survive and keep any returned pointer
        // inside the input, on every malformed shape, not just valid UTF-8.
        for (sz_normal_form_t normal_form : normal_forms_) {
            sz_cptr_t const found = kernel_result<sz_cptr_t>(kernels.find_denormalized, input, (sz_size_t)input_length,
                                                             normal_form);
            if (found == STRINGZILLA_NULL_CHAR) continue;
            if (found >= input && found <= input + input_length) continue;
            fmt::println(stderr, "normalize violation returned out-of-bounds pointer (form={}, input={})",
                         (int)normal_form, input_length);
            print_utf8_test_bytes_("input", {input, input_length});
            expect_true(false, "Normalization-violation finder returned a pointer outside the input");
        }

        // The normalizer asserts internally on malformed bytes, so it only sees inputs that pass
        // `sz_utf8_find_malformed`, and its output must still stay within the bound.
        if (sz_utf8_find_malformed(input, (sz_size_t)input_length) == STRINGZILLA_NULL_CHAR) {
            for (sz_normal_form_t normal_form : normal_forms_) {
                std::size_t const bound = sz_utf8_normalize_target_capacity(input_length, normal_form);
                with_guarded_buffer_(bound, [&](sz_ptr_t output, std::size_t) {
                    sz_size_t const normalized = kernel_result<sz_size_t>(kernels.normalize, input,
                                                                          (sz_size_t)input_length, normal_form, output);
                    if (normalized > bound) {
                        fmt::println(stderr, "Norm returned {} bytes for {} input bytes (form={}, bound {})",
                                     (std::size_t)normalized, input_length, (int)normal_form, bound);
                        print_utf8_test_bytes_("input", {input, input_length});
                        expect_true(false, "Normalizer output must stay within the documented bound");
                    }
                });
            }
        }
    };

    for_each_adversarial_utf8_input_(generator, scaled_iterations(10000), check);
}

#pragma endregion UTF8 Normalization

#pragma region UTF8 Uncased

/** One backend's case folder, case-insensitive search and order, and cased-rune finder. */
struct utf8_uncased_kernels_t {
    sz_kernel_utf8_uncased_fold_t fold;
    sz_kernel_utf8_uncased_search_t search;
    sz_kernel_utf8_uncased_order_t order;
    sz_kernel_utf8_find_cased_t find_cased;
};

/** Prepares @p needle with the serial analysis, the one every uncased search backend consumes. */
inline sz_utf8_uncased_needle_t uncased_needle_(char const *needle, sz_size_t needle_length) {
    sz_utf8_uncased_needle_t prepared;
    expect_equal(sz_utf8_uncased_needle_init_serial(needle, needle_length, &prepared, nullptr), sz_success_k);
    return prepared;
}

/** Runs one uncased-find backend over a known case and asserts the match offset and length. */
inline void check_uncased_search_unit_(                                                    //
    sz_kernel_utf8_uncased_search_t find, char const *haystack, sz_size_t haystack_length, //
    char const *needle, sz_size_t needle_length,                                           //
    sz_size_t expected_offset, sz_size_t expected_length) {
    sz_utf8_uncased_needle_t const prepared = uncased_needle_(needle, needle_length);
    sz_cptr_t match = STRINGZILLA_NULL_CHAR;
    sz_size_t match_length = 0;
    expect_equal(find(haystack, haystack_length, &prepared, &match, &match_length, nullptr), sz_success_k);
    expect_true(match != STRINGZILLA_NULL_CHAR);
    expect_equal((sz_size_t)(match - haystack), expected_offset);
    expect_equal(match_length, expected_length);
}

/** Runs one uncased-fold backend over @p input and asserts the folded bytes equal @p expected. */
inline void check_uncased_fold_unit_( //
    sz_kernel_utf8_uncased_fold_t fold, char const *input, sz_size_t input_length, char const *expected) {
    char produced[64];
    sz_size_t produced_length = kernel_result<sz_size_t>(fold, input, input_length, produced);
    sz_size_t const expected_length = (sz_size_t)std::strlen(expected);
    expect_equal(produced_length, expected_length);
    expect_equal(std::memcmp(produced, expected, expected_length), 0);
}

/** The at most three runes @p rune folds to, into @p folded, by the serial fold of its UTF-8. */
inline sz_size_t uncased_fold_rune_(sz_rune_t rune, sz_rune_t *folded) {
    sz_u8_t utf8[4];
    sz_size_t const length = (sz_size_t)sz_rune_encode(rune, utf8);
    char target[12];
    sz_size_t const target_length = kernel_result<sz_size_t>(sz_utf8_uncased_fold_serial, (sz_cptr_t)utf8, length,
                                                             target);
    sz_size_t count = 0;
    for (char const *cursor = target, *end = target + target_length; cursor < end; ++count)
        cursor += sz_rune_decode(cursor, end, folded + count);
    return count;
}

/**
 *  @brief Independent ground-truth uncased search: `fold(needle)` as a run of `fold(haystack)`.
 *
 *  Folds the haystack codepoint by codepoint into fixed-size arrays, recording each folded rune's
 *  source byte span, then folds the needle and slides it over the folded stream. The earliest run
 *  wins; the reported offset and length snap to the source codepoint boundaries, so a match that
 *  begins or ends mid-expansion ("sss" inside "ssss" from "ßß") is reported in original haystack
 *  bytes. Depends on no production kernel, so it catches bugs the base-vs-SIMD differential cannot:
 *  those where every backend agrees yet all of them are wrong. Mirrors the Python reference,
 *  @c _reference_case_insensitive_find.
 */
inline sz_cptr_t reference_uncased_search_(char const *haystack, std::size_t haystack_length, //
                                           char const *needle, std::size_t needle_length, std::size_t *match_length) {

    // The adversarial harnesses below cap haystacks at 128 bytes and needles at 32; folding can
    // triple the rune count, so these fixed windows stay comfortably ahead of the longest input.
    sz_rune_t needle_folded[128];
    std::size_t needle_folded_count = 0;
    for (char const *cursor = needle, *end = needle + needle_length; cursor < end;) {
        sz_rune_t rune;
        sz_rune_length_t rune_length = sz_rune_decode(cursor, end, &rune);
        if (rune_length == sz_rune_invalid_k) { // Malformed byte is its own 1-byte maximal subpart, copied unfolded
            expect_true(needle_folded_count < 128, "reference needle buffer overflow");
            needle_folded[needle_folded_count++] = (sz_u8_t)*cursor;
            ++cursor;
            continue;
        }
        sz_rune_t folded[3];
        sz_size_t folded_count = uncased_fold_rune_(rune, folded);
        for (sz_size_t index = 0; index < folded_count; ++index) {
            expect_true(needle_folded_count < 128, "reference needle buffer overflow");
            needle_folded[needle_folded_count++] = folded[index];
        }
        cursor += rune_length;
    }
    if (needle_folded_count == 0) {
        *match_length = 0;
        return haystack;
    }

    sz_rune_t haystack_folded[512];
    sz_cptr_t source_begin[512], source_end[512];
    std::size_t haystack_folded_count = 0;
    for (char const *cursor = haystack, *end = haystack + haystack_length; cursor < end;) {
        sz_rune_t rune;
        sz_rune_length_t rune_length = sz_rune_decode(cursor, end, &rune);
        if (rune_length == sz_rune_invalid_k) { // Malformed byte is its own 1-byte maximal subpart, copied unfolded
            expect_true(haystack_folded_count < 512, "reference haystack buffer overflow");
            haystack_folded[haystack_folded_count] = (sz_u8_t)*cursor;
            source_begin[haystack_folded_count] = cursor;
            source_end[haystack_folded_count] = cursor + 1;
            ++haystack_folded_count;
            ++cursor;
            continue;
        }
        sz_rune_t folded[3];
        sz_size_t folded_count = uncased_fold_rune_(rune, folded);
        for (sz_size_t index = 0; index < folded_count; ++index) {
            expect_true(haystack_folded_count < 512, "reference haystack buffer overflow");
            haystack_folded[haystack_folded_count] = folded[index];
            source_begin[haystack_folded_count] = cursor;
            source_end[haystack_folded_count] = cursor + rune_length;
            ++haystack_folded_count;
        }
        cursor += rune_length;
    }

    for (std::size_t start = 0; start + needle_folded_count <= haystack_folded_count; ++start) {
        bool equal = true;
        for (std::size_t index = 0; index < needle_folded_count; ++index)
            if (haystack_folded[start + index] != needle_folded[index]) {
                equal = false;
                break;
            }
        if (!equal) continue;
        *match_length = (std::size_t)(source_end[start + needle_folded_count - 1] - source_begin[start]);
        return source_begin[start];
    }
    *match_length = 0;
    return STRINGZILLA_NULL_CHAR;
}

/**
 *  @brief Runs one uncased find query through two backends and the reference, which must all agree.
 *
 *  Both the match pointer offset and the matched length must agree across the base backend, the
 *  SIMD backend, and the independent fold-subset reference, including the not-found case. Because
 *  the SIMD kernels delegate short needles to the serial path, a base-vs-SIMD-only check is blind
 *  to a bug both share; the reference leg closes that gap. On mismatch prints the needle and
 *  haystack as hex.
 */
inline void check_uncased_search_three_way_(                                              //
    sz_kernel_utf8_uncased_search_t find_base, sz_kernel_utf8_uncased_search_t find_simd, //
    char const *haystack, std::size_t haystack_length,                                    //
    char const *needle, std::size_t needle_length, char const *test_name) {

    sz_utf8_uncased_needle_t const prepared = uncased_needle_(needle, needle_length);
    sz_size_t base_matched = 0, simd_matched = 0;
    sz_cptr_t base_result = STRINGZILLA_NULL_CHAR, simd_result = STRINGZILLA_NULL_CHAR;
    expect_equal(find_base(haystack, haystack_length, &prepared, &base_result, &base_matched, nullptr), sz_success_k);
    expect_equal(find_simd(haystack, haystack_length, &prepared, &simd_result, &simd_matched, nullptr), sz_success_k);

    std::size_t reference_matched = 0;
    sz_cptr_t reference_result = reference_uncased_search_(haystack, haystack_length, needle, needle_length,
                                                           &reference_matched);

    bool const base_matches_simd = base_result == simd_result &&
                                   (base_result == STRINGZILLA_NULL_CHAR || base_matched == simd_matched);
    bool const base_matches_reference = base_result == reference_result &&
                                        (base_result == STRINGZILLA_NULL_CHAR || base_matched == reference_matched);
    bool const simd_matches_reference = simd_result == reference_result &&
                                        (simd_result == STRINGZILLA_NULL_CHAR || simd_matched == reference_matched);
    if (base_matches_simd && base_matches_reference && simd_matches_reference) return;

    long const base_offset = base_result ? (long)(base_result - haystack) : -1L;
    long const simd_offset = simd_result ? (long)(simd_result - haystack) : -1L;
    long const reference_offset = reference_result ? (long)(reference_result - haystack) : -1L;
    fmt::println(stderr,
                 "{} FAIL: base offset={} len={} | simd offset={} len={} kernel={} | reference offset={} len={}",
                 test_name, base_offset, (std::size_t)base_matched, simd_offset, (std::size_t)simd_matched,
                 prepared.script, reference_offset, (std::size_t)reference_matched);
    print_utf8_test_bytes_("needle  ", {needle, needle_length});
    print_utf8_test_bytes_("haystack", {haystack, haystack_length});
    expect_true(base_matches_reference, "Uncased find base backend disagrees with the reference");
    expect_true(simd_matches_reference, "Uncased find SIMD backend disagrees with the reference");
    expect_true(base_matches_simd, "Uncased find backends disagree with each other");
}

/**
 *  @brief Fuzz tests uncased UTF-8 substring search with controlled haystack sizes.
 *
 *  Uses two verification modes:
 *  - Exhaustive, @p max_needles_per_haystack = 0: tests all N × (N + 1) / 2 substrings of each
 *    folded haystack
 *  - Sampled, @p max_needles_per_haystack > 0: tests up to that many random substrings per haystack
 *
 *  Algorithm:
 *  1. Generate random haystack of about @p haystack_length runes from character pool
 *  2. Case-fold the haystack
 *  3. Extract needles from folded haystack (guarantees needle exists uncasedly)
 *  4. Search needle in original (unfolded) haystack with both serial and SIMD
 *  5. Both must return identical positions
 *
 *  @param[in] haystack_length Target number of bytes in each haystack.
 *  @param[in] max_needles_per_haystack Zero for exhaustive, or how many to sample per haystack.
 *  @param[in] total_queries Total needle searches to perform across all haystacks.
 */
inline void check_uncased_search_fuzz_(split_mix_generator_t &generator, sz_kernel_utf8_uncased_search_t find_serial,
                                       sz_kernel_utf8_uncased_search_t find_simd,
                                       sz_kernel_utf8_uncased_fold_t uncased_fold, sz_kernel_utf8_seek_t utf8_seek,
                                       sz_kernel_utf8_count_t utf8_count, std::size_t haystack_length,
                                       std::size_t max_needles_per_haystack, std::size_t total_queries) {

    // Single ASCII bytes for mixing, drawn as the first entries of the pool below
    std::string_view const ascii_pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123 .,!?";

    // Character pool with normal + weird Unicode characters from safety profiles
    char const *char_pool[] = {
        // ASCII words for realistic text patterns
        "Hello",
        "World",
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",

        // Folded forms of the multi-byte danger characters, so both directions of a fold are tested
        "ss",  // ß (U+00DF, C3 9F) and ẞ (U+1E9E, E1 BA 9E) fold to this
        "fi",  // ﬁ (U+FB01, EF AC 81) folds to this
        "fl",  // ﬂ (U+FB02, EF AC 82) folds to this
        "ff",  // ﬀ (U+FB00, EF AC 80) folds to this
        "ffi", // ﬃ (U+FB03, EF AC 83) folds to this
        "ffl", // ﬄ (U+FB04, EF AC 84) folds to this
        "st",  // ﬅ (U+FB05), ﬆ (U+FB06) fold to this
        "k",   // K (U+212A, E2 84 AA) Kelvin folds to this
        "s",   // ſ (U+017F, C5 BF) Long S folds to this

        // Latin-1/Extended (Western European)
        "\xC3\x9F", // 'ß' (U+00DF, C3 9F) - Latin Small Letter Sharp S (folds to ss)
        "\xC3\xB6", // 'ö' (U+00F6, C3 B6) - Latin Small Letter O with Diaeresis
        "\xC3\x96", // 'Ö' (U+00D6, C3 96) - Latin Capital Letter O with Diaeresis
        "\xC3\xBC", // 'ü' (U+00FC, C3 BC) - Latin Small Letter U with Diaeresis
        "\xC3\x9C", // 'Ü' (U+00DC, C3 9C) - Latin Capital Letter U with Diaeresis
        "\xC3\xA4", // 'ä' (U+00E4, C3 A4) - Latin Small Letter A with Diaeresis
        "\xC3\x84", // 'Ä' (U+00C4, C3 84) - Latin Capital Letter A with Diaeresis
        "\xC3\xA9", // 'é' (U+00E9, C3 A9) - Latin Small Letter E with Acute
        "\xC3\x89", // 'É' (U+00C9, C3 89) - Latin Capital Letter E with Acute
        "\xC3\xA0", // 'à' (U+00E0, C3 A0) - Latin Small Letter A with Grave
        "\xC3\x80", // 'À' (U+00C0, C3 80) - Latin Capital Letter A with Grave
        "\xC3\xB1", // 'ñ' (U+00F1, C3 B1) - Latin Small Letter N with Tilde
        "\xC3\x91", // 'Ñ' (U+00D1, C3 91) - Latin Capital Letter N with Tilde
        "\xC2\xAA", // 'ª' (U+00AA, C2 AA) - Feminine Ordinal Indicator (caseless)
        "\xC2\xBA", // 'º' (U+00BA, C2 BA) - Masculine Ordinal Indicator (caseless)
        "\xC2\xB5", // 'µ' (U+00B5, C2 B5) - Micro Sign (folds to Greek mu)
        "\xC3\x85", // 'Å' (U+00C5, C3 85) - Latin Capital Letter A with Ring Above
        "\xC3\xA5", // 'å' (U+00E5, C3 A5) - Latin Small Letter A with Ring Above
        "\xC5\xBF", // 'ſ' (U+017F, C5 BF) - Latin Small Letter Long S (folds to regular s)

        // Kelvin sign and Angstrom sign
        "\xE2\x84\xAA", // 'K' (U+212A, E2 84 AA) - Kelvin Sign (folds to ASCII k)
        "\xE2\x84\xAB", // 'Å' (U+212B, E2 84 AB) - Angstrom Sign (folds to Latin-1 a-ring)

        // Turkish
        "\xC4\xB0", // 'İ' (U+0130, C4 B0) - Latin Capital Letter I with Dot Above
        "\xC4\xB1", // 'ı' (U+0131, C4 B1) - Latin Small Letter Dotless I

        // Cyrillic (Russian, Ukrainian)
        "\xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82", // "привет" (Cyrillic privet) - Russian Hello
        "\xD0\x9C\xD0\xBE\xD1\x81\xD0\xBA\xD0\xB2\xD0\xB0", // "Москва" (Cyrillic Moskva) - Moscow
        "\xD0\xB0",                                         // 'а' (U+0430, D0 B0) - Cyrillic Small Letter A
        "\xD0\x90",                                         // 'А' (U+0410, D0 90) - Cyrillic Capital Letter A
        "\xD0\xB1",                                         // 'б' (U+0431, D0 B1) - Cyrillic Small Letter Be
        "\xD0\x91",                                         // 'Б' (U+0411, D0 91) - Cyrillic Capital Letter Be
        "\xD0\xB2",                                         // 'в' (U+0432, D0 B2) - Cyrillic Small Letter Ve
        "\xD0\x92",                                         // 'В' (U+0412, D0 92) - Cyrillic Capital Letter Ve

        // Greek (including final sigma)
        "\xCE\xB1",                         // 'α' (U+03B1, CE B1) - Greek Small Letter Alpha
        "\xCE\x91",                         // 'Α' (U+0391, CE 91) - Greek Capital Letter Alpha
        "\xCE\xB2",                         // 'β' (U+03B2, CE B2) - Greek Small Letter Beta
        "\xCE\x92",                         // 'Β' (U+0392, CE 92) - Greek Capital Letter Beta
        "\xCF\x83",                         // 'σ' (U+03C3, CF 83) - Greek Small Letter Sigma
        "\xCE\xA3",                         // 'Σ' (U+03A3, CE A3) - Greek Capital Letter Sigma
        "\xCF\x82",                         // 'ς' (U+03C2, CF 82) - Greek Small Letter Final Sigma
        "\xCE\xBA\xCF\x8C\xCF\x83\xCE\xBC", // "κόσμ" (Greek kosm) - World

        // Greek symbol forms (fold to normal counterparts - danger zone chars)
        "\xCF\x90", // 'ϐ' (U+03D0, CF 90) - Greek Beta Symbol → β
        "\xCF\x91", // 'ϑ' (U+03D1, CF 91) - Greek Theta Symbol → θ
        "\xCF\x95", // 'ϕ' (U+03D5, CF 95) - Greek Phi Symbol → φ
        "\xCF\x96", // 'ϖ' (U+03D6, CF 96) - Greek Pi Symbol → π
        "\xCF\xB0", // 'ϰ' (U+03F0, CF B0) - Greek Kappa Symbol → κ
        "\xCF\xB1", // 'ϱ' (U+03F1, CF B1) - Greek Rho Symbol → ρ
        "\xCF\xB5", // 'ϵ' (U+03F5, CF B5) - Greek Lunate Epsilon Symbol → ε

        // Greek with dialytika + tonos (expand to base + combining marks)
        "\xCE\x90", // 'ΐ' (U+0390, CE 90) - Greek Small Letter Iota with Dialytika and Tonos
        "\xCE\xB0", // 'ΰ' (U+03B0, CE B0) - Greek Small Letter Upsilon with Dialytika and Tonos

        // Armenian
        "\xD5\xA2\xD5\xA1\xD6\x80\xD5\xA5\xD5\xBE", // "բարև" (Armenian barev) - Hello
        "\xD4\xB2\xD4\xB1\xD5\x90\xD4\xB5\xD5\x8E", // "ԲԱՐԵՒ" (Armenian BAREV) - HELLO
        "\xD5\xA5",                                 // 'ե' (U+0565, D5 A5) - Armenian Small Letter Ech
        "\xD6\x87",                                 // 'և' (U+0587, D6 87) - Armenian Small Ligature Ech Yiwn

        // Vietnamese/Latin Extended Additional
        "\xE1\xBB\x87", // 'ệ' (U+1EC7, E1 BB 87) - Latin Small Letter E with Circumflex and Dot Below
        "\xE1\xBB\x86", // 'Ệ' (U+1EC6, E1 BB 86) - Latin Capital Letter E with Circumflex and Dot Below
        "\xE1\xBA\xA1", // 'ạ' (U+1EA1, E1 BA A1) - Latin Small Letter A with Dot Below
        "\xE1\xBA\xA0", // 'Ạ' (U+1EA0, E1 BA A0) - Latin Capital Letter A with Dot Below
        "\xC4\x90",     // 'Đ' (U+0110, C4 90) - Latin Capital Letter D with Stroke
        "\xC4\x91",     // 'đ' (U+0111, C4 91) - Latin Small Letter D with Stroke
        "\xC6\xA0",     // 'Ơ' (U+01A0, C6 A0) - Latin Capital Letter O with Horn
        "\xC6\xA1",     // 'ơ' (U+01A1, C6 A1) - Latin Small Letter O with Horn

        // Latin ligatures (one-to-many folding)
        "\xEF\xAC\x80", // 'ﬀ' (U+FB00, EF AC 80) - Latin Small Ligature ff
        "\xEF\xAC\x81", // 'ﬁ' (U+FB01, EF AC 81) - Latin Small Ligature fi
        "\xEF\xAC\x82", // 'ﬂ' (U+FB02, EF AC 82) - Latin Small Ligature fl
        "\xEF\xAC\x83", // 'ﬃ' (U+FB03, EF AC 83) - Latin Small Ligature ffi
        "\xEF\xAC\x84", // 'ﬄ' (U+FB04, EF AC 84) - Latin Small Ligature ffl
        "\xEF\xAC\x85", // 'ﬅ' (U+FB05, EF AC 85) - Latin Small Ligature Long S T
        "\xEF\xAC\x86", // 'ﬆ' (U+FB06, EF AC 86) - Latin Small Ligature St

        // Armenian ligatures (one-to-many folding)
        "\xEF\xAC\x93", // 'ﬓ' (U+FB13, EF AC 93) - Armenian Small Ligature Men Now
        "\xEF\xAC\x94", // 'ﬔ' (U+FB14, EF AC 94) - Armenian Small Ligature Men Ech
        "\xEF\xAC\x95", // 'ﬕ' (U+FB15, EF AC 95) - Armenian Small Ligature Men Ini
        "\xEF\xAC\x96", // 'ﬖ' (U+FB16, EF AC 96) - Armenian Small Ligature Vew Now
        "\xEF\xAC\x97", // 'ﬗ' (U+FB17, EF AC 97) - Armenian Small Ligature Men Xeh

        // One-to-many expansions (U+1E96-1E9A)
        "\xE1\xBA\x96", // 'ẖ' (U+1E96, E1 BA 96) - Latin Small Letter H with Line Below
        "\xE1\xBA\x97", // 'ẗ' (U+1E97, E1 BA 97) - Latin Small Letter T with Diaeresis
        "\xE1\xBA\x98", // 'ẘ' (U+1E98, E1 BA 98) - Latin Small Letter W with Ring Above
        "\xE1\xBA\x99", // 'ẙ' (U+1E99, E1 BA 99) - Latin Small Letter Y with Ring Above
        "\xE1\xBA\x9A", // 'ẚ' (U+1E9A, E1 BA 9A) - Latin Small Letter A with Right Half Ring

        // Capital Eszett (U+1E9E) - folds to ss
        "\xE1\xBA\x9E", // 'ẞ' (U+1E9E, E1 BA 9E) - Latin Capital Letter Sharp S

        // Lowercase Sharp S (U+00DF) - folds to ss (critical danger char!)
        "\xC3\x9F", // 'ß' (U+00DF, C3 9F) - Latin Small Letter Sharp S → ss

        // Long S with dot above (U+1E9B) - folds to 'ṡ'
        "\xE1\xBA\x9B", // 'ẛ' (U+1E9B, E1 BA 9B) - Latin Small Letter Long S with Dot Above

        // Ohm sign - folds to Greek omega (danger char!)
        "\xE2\x84\xA6", // 'Ω' (U+2126, E2 84 A6) - Ohm Sign → ω (U+03C9)

        // Afrikaans n-apostrophe (U+0149) → 'n
        "\xC5\x89", // 'ŉ' (U+0149, C5 89) - Latin Small Letter N Preceded by Apostrophe

        // J-caron (U+01F0) → j + combining caron
        "\xC7\xB0", // 'ǰ' (U+01F0, C7 B0) - Latin Small Letter J with Caron

        // Modifier letter apostrophe (U+02BC) - context for n
        "\xCA\xBC", // 'ʼ' (U+02BC, CA BC) - Modifier Letter Apostrophe

        // Modifier letter right half ring (U+02BE) - context for a
        "\xCA\xBE", // 'ʾ' (U+02BE, CA BE) - Modifier Letter Right Half Ring

        // Georgian (exercises the Georgian SIMD fold kernel across its three case blocks)
        "\xE1\x82\xA0", // 'Ⴀ' (U+10A0, E1 82 A0) - Georgian Capital Letter An (Asomtavruli, folds to Mkhedruli)
        "\xE1\x82\xB0", // 'Ⴐ' (U+10B0, E1 82 B0) - Georgian Capital Letter Ras (Asomtavruli)
        "\xE1\x83\x90", // 'ა' (U+10D0, E1 83 90) - Georgian Letter An (Mkhedruli, caseless lowercase)
        "\xE1\x83\x91", // 'ბ' (U+10D1, E1 83 91) - Georgian Letter Ban (Mkhedruli)
        "\xE1\xB2\x90", // 'Ა' (U+1C90, E1 B2 90) - Georgian Mtavruli Capital Letter An (folds to Mkhedruli)
        "\xE1\xB2\xBF", // 'Ჿ' (U+1CBF, E1 B2 BF) - Georgian Mtavruli Capital Letter Caucasian Cudzin

        // Caseless scripts (for coverage)
        "\xE4\xB8\xAD\xE6\x96\x87", // "中文" (CJK zhongwen) - Caseless
        "\xE3\x81\x82\xE3\x81\x84", // "あい" (Hiragana ai) - Caseless
        "\xF0\x9F\x98\x80",         // '😀' (U+1F600, F0 9F 98 80) - Grinning Face
    };
    std::size_t const pool_size = ascii_pool.size() + span_over(char_pool).size();
    std::uniform_int_distribution<std::size_t> pool_dist(0, pool_size - 1);

    std::size_t queries_remaining = total_queries;
    std::size_t haystacks_tested = 0;

    // Pre-allocate buffers - reusable between iterations
    std::string haystack;
    std::vector<char> haystack_folded;
    haystack.reserve(haystack_length);

    while (queries_remaining > 0) {
        // 1. Generate random haystack of ~haystack_length bytes
        haystack.clear();
        while (haystack.size() < haystack_length) {
            std::size_t const index = pool_dist(generator);
            if (index < ascii_pool.size()) haystack += ascii_pool[index];
            else haystack += char_pool[index - ascii_pool.size()];
        }

        // 2. Case-fold the haystack - expands up to 3x
        haystack_folded.resize(haystack.size() * 3);
        haystack_folded.resize(
            kernel_result<sz_size_t>(uncased_fold, haystack.data(), haystack.size(), haystack_folded.data()));
        if (haystack_folded.empty()) continue;

        // 3. Count runes in folded haystack
        sz_size_t runes_in_folded_haystack = kernel_result<sz_size_t>(utf8_count, haystack_folded.data(),
                                                                      haystack_folded.size());
        if (runes_in_folded_haystack < 2) continue;

        // 4. Calculate needles for this haystack
        std::size_t const needles_in_this_haystack =
            max_needles_per_haystack == 0 ? ((runes_in_folded_haystack * (runes_in_folded_haystack + 1)) / 2)
                                          : min_of(max_needles_per_haystack, queries_remaining);

        // Helper to extract needle from folded haystack and test both implementations
        auto test_needle = [&](sz_size_t start, sz_size_t rune_count) -> bool {
            sz_cptr_t needle_start = (start == 0) ? haystack_folded.data()
                                                  : kernel_result<sz_cptr_t>(utf8_seek, haystack_folded.data(),
                                                                             haystack_folded.size(), start);
            sz_cptr_t needle_end = ((start + rune_count) == runes_in_folded_haystack)
                                       ? haystack_folded.data() + haystack_folded.size()
                                       : kernel_result<sz_cptr_t>(utf8_seek, haystack_folded.data(),
                                                                  haystack_folded.size(), start + rune_count);
            if (!needle_start || !needle_end || needle_end <= needle_start) return false;

            sz_size_t needle_bytes = needle_end - needle_start;
            sz_size_t serial_matched = 0, simd_matched = 0;
            sz_cptr_t serial_result = STRINGZILLA_NULL_CHAR, simd_result = STRINGZILLA_NULL_CHAR;
            sz_utf8_uncased_needle_t const prepared = uncased_needle_(needle_start, needle_bytes);

            expect_equal(
                find_serial(haystack.data(), haystack.size(), &prepared, &serial_result, &serial_matched, nullptr),
                sz_success_k);
            expect_equal(find_simd(haystack.data(), haystack.size(), &prepared, &simd_result, &simd_matched, nullptr),
                         sz_success_k);

            if (serial_result != simd_result || serial_matched != simd_matched) {
                sz_size_t serial_off = serial_result ? (sz_size_t)(serial_result - haystack.data())
                                                     : STRINGZILLA_SIZE_MAX;
                sz_size_t simd_off = simd_result ? (sz_size_t)(simd_result - haystack.data()) : STRINGZILLA_SIZE_MAX;
                sz_size_t print_start = (serial_off != STRINGZILLA_SIZE_MAX && serial_off > 20) ? serial_off - 20 : 0;
                sz_size_t print_end = (serial_off != STRINGZILLA_SIZE_MAX)
                                          ? min_of(serial_off + needle_bytes + 20, haystack.size())
                                          : min_of((sz_size_t)50, haystack.size());
                std::string_view const needle_shown(needle_start, min_of(needle_bytes, (sz_size_t)50));
                std::string_view const haystack_shown(haystack.data() + print_start, print_end - print_start);
                fmt::print(stderr, R"(FUZZ FAIL haystack={haystacks} start={start} rune_count={runes}
  Haystack len={haystack_length}, needle len={needle_length}
  Needle bytes: {needle:02X}
  Serial: offset={serial_offset}, len={serial_length}
  SIMD:   offset={simd_offset}, len={simd_length}
  Prepared needle: script={kernel} offset_in_unfolded={unfolded_offset}, length_in_unfolded={unfolded_length}
  Haystack bytes from offset {shown_from}:
    {haystack:02X}
)",
                           fmt::arg("haystacks", haystacks_tested), fmt::arg("start", start),
                           fmt::arg("runes", rune_count), fmt::arg("haystack_length", haystack.size()),
                           fmt::arg("needle_length", needle_bytes), fmt::arg("needle", hex_bytes(needle_shown)),
                           fmt::arg("serial_offset", (sz_ssize_t)serial_off), fmt::arg("serial_length", serial_matched),
                           fmt::arg("simd_offset", (sz_ssize_t)simd_off), fmt::arg("simd_length", simd_matched),
                           fmt::arg("kernel", prepared.script),
                           fmt::arg("unfolded_offset", prepared.offset_in_unfolded),
                           fmt::arg("unfolded_length", prepared.length_in_unfolded),
                           fmt::arg("shown_from", print_start), fmt::arg("haystack", hex_bytes(haystack_shown)));
                expect_equal(serial_result, simd_result, "Fuzz offset mismatch");
                expect_equal(serial_matched, simd_matched, "Fuzz length mismatch");
            }
            return true;
        };

        // 5. Generate and test needles
        if (max_needles_per_haystack == 0) {
            // Exhaustive mode: every possible (start, length) pair from folded haystack
            for (sz_size_t start = 0; start < runes_in_folded_haystack && queries_remaining > 0; ++start) {
                for (sz_size_t rune_count = 1; rune_count <= runes_in_folded_haystack - start && queries_remaining > 0;
                     ++rune_count) {
                    if (test_needle(start, rune_count)) --queries_remaining;
                }
            }
        }
        else {
            // Sampled mode: random (start, length) pairs
            std::uniform_int_distribution<sz_size_t> start_dist(0, runes_in_folded_haystack - 1);
            for (std::size_t i = 0; i < needles_in_this_haystack && queries_remaining > 0; ++i) {
                sz_size_t start = start_dist(generator);
                std::uniform_int_distribution<sz_size_t> rune_count_dist(1, runes_in_folded_haystack - start);
                if (test_needle(start, rune_count_dist(generator))) --queries_remaining;
            }
        }

        ++haystacks_tested;
    }
}

/** One codepoint whose case fold isn't the identity, in runes and in UTF-8. */
struct uncased_fold_t {
    sz_rune_t preimage;
    sz_rune_t folded_runes[3];
    sz_size_t folded_count;
    sz_u8_t preimage_utf8[4];
    std::size_t preimage_length;
    sz_u8_t folded_utf8[12];
    std::size_t folded_length;
};

/**
 *  @brief Every non-identity fold in Unicode, derived from @c sz_utf8_uncased_fold_serial.
 *
 *  The whole-range scan is slow, so a battery derives it once and hands it to each enumerator.
 */
inline std::vector<uncased_fold_t> uncased_folds_() {
    std::vector<uncased_fold_t> folds;
    for (sz_rune_t preimage = 0; preimage <= 0x10FFFF; ++preimage) {
        if (preimage >= 0xD800 && preimage <= 0xDFFF) continue; // Surrogates aren't valid UTF-8
        uncased_fold_t fold;
        fold.preimage = preimage;
        fold.folded_count = uncased_fold_rune_(preimage, fold.folded_runes);
        if (fold.folded_count == 1 && fold.folded_runes[0] == preimage) continue; // Identity folds are inert
        fold.preimage_length = (std::size_t)sz_rune_encode(preimage, fold.preimage_utf8);
        fold.folded_length = 0;
        for (sz_size_t index = 0; index < fold.folded_count; ++index)
            fold.folded_length += (std::size_t)sz_rune_encode(fold.folded_runes[index],
                                                              fold.folded_utf8 + fold.folded_length);
        folds.push_back(fold);
    }
    return folds;
}

/**
 *  @brief Differential adversarial test for uncased search over @b all fold preimages.
 *
 *  Random fuzzing rarely places a rare preimage (like 'ϴ' U+03F4 → 'θ') right where a SIMD
 *  danger-detection "alarm" crosses a chunk boundary - structured enumeration does. For every
 *  codepoint whose fold differs from identity, the folded output becomes the needle (bare,
 *  "x"-prefixed, "x"-suffixed) and the UTF-8 @b preimage hides in 'y'-padded haystacks at
 *  offsets straddling the 64-byte SIMD chunk boundary. Haystacks are built both with and
 *  without the mirroring "x" context, so the not-found path meets the same adversarial shapes.
 */
inline void check_uncased_search_preimages_(std::vector<uncased_fold_t> const &folds,
                                            sz_kernel_utf8_uncased_search_t find_base,
                                            sz_kernel_utf8_uncased_search_t find_simd) {
    std::size_t const offsets[] = {0, 14, 15, 16, 17, 30, 31, 32, 33, 61, 62, 63, 64, 65};
    std::size_t const offsets_count = span_over(offsets).size();
    std::size_t const padding_length = 16;

    char needle[16];   // Longest folded form is 9 bytes, plus one ASCII context byte
    char haystack[96]; // Largest offset 65, plus context, plus a 4-byte preimage, plus padding

    std::size_t const preimage_stride = sweep_stride(test_run.settings.scale / 10);

    for (std::size_t fold_index = 0; fold_index < folds.size(); fold_index += preimage_stride) {
        uncased_fold_t const &fold = folds[fold_index];

        // Needle variants: 0 = bare folded form, 1 = "x"-prefixed, 2 = "x"-suffixed
        for (std::size_t variant = 0; variant < 3; ++variant) {
            std::size_t needle_length = 0;
            if (variant == 1) needle[needle_length++] = 'x';
            std::memcpy(needle + needle_length, fold.folded_utf8, fold.folded_length);
            needle_length += fold.folded_length;
            if (variant == 2) needle[needle_length++] = 'x';

            // With the mirroring "x" context the needle must match through the fold expansion;
            // without it both backends must agree on the not-found result. The bare variant has
            // no context to mirror, so it runs once.
            for (std::size_t with_context = variant == 0 ? 1 : 0; with_context < 2; ++with_context) {
                for (std::size_t offset_index = 0; offset_index < offsets_count; ++offset_index) {
                    std::size_t haystack_length = 0;
                    while (haystack_length < offsets[offset_index]) haystack[haystack_length++] = 'y';
                    if (variant == 1 && with_context) haystack[haystack_length++] = 'x';
                    std::memcpy(haystack + haystack_length, fold.preimage_utf8, fold.preimage_length);
                    haystack_length += fold.preimage_length;
                    if (variant == 2 && with_context) haystack[haystack_length++] = 'x';
                    for (std::size_t i = 0; i < padding_length; ++i) haystack[haystack_length++] = 'y';

                    check_uncased_search_three_way_(find_base, find_simd, haystack, haystack_length, needle,
                                                    needle_length, "preimage find");
                }
            }
        }
    }
}

/**
 *  @brief Differential test for matches sitting at the very tail of the haystack, where the
 *      haystack span is wider or narrower than the folded needle window.
 *
 *  Expanding preimages ('ᾳ' U+1FB3 → "αι", 'ß' → "ss", the ﬁ/ﬀ/ﬃ ligatures, 'ŉ' U+0149) and
 *  shrinking ones ('K' Kelvin U+212A → "k", 'Å' Angstrom U+212B → "å") break the byte-for-byte
 *  relation between haystack and folded needle - exactly where SIMD tail danger-windows get cut
 *  short. The set is derived generatively: every preimage whose folded UTF-8 byte length differs
 *  from its own. Each lands within the last @c needle_window bytes (windows 4..16) of haystacks
 *  whose filler also sweeps the 64-byte SIMD chunk boundary.
 */
inline void check_uncased_search_tails_(std::vector<uncased_fold_t> const &folds,
                                        sz_kernel_utf8_uncased_search_t find_base,
                                        sz_kernel_utf8_uncased_search_t find_simd) {
    std::vector<uncased_fold_t> expanding_preimages;
    for (uncased_fold_t const &fold : folds)
        if (fold.folded_length != fold.preimage_length) // Same width → not a tail-expansion shape
            expanding_preimages.push_back(fold);

    std::size_t const filler_lengths[] = {0, 1, 2, 14, 15, 16, 17, 30, 31, 32, 33, 59, 60, 61, 62, 63, 64, 65};
    std::size_t const filler_lengths_count = span_over(filler_lengths).size();
    std::size_t const needle_window_max = 16; // Tail paddings 0..15 keep the preimage within the last 4..16 bytes

    char needle[32];    // Two folded forms of up to 12 bytes, or one with an ASCII context byte
    char haystack[128]; // Largest filler 65, plus context, plus two 4-byte preimages, plus tail padding

    std::size_t const entry_stride = sweep_stride(test_run.settings.scale / 10);
    for (std::size_t entry_index = 0; entry_index < expanding_preimages.size(); entry_index += entry_stride) {
        uncased_fold_t const &entry = expanding_preimages[entry_index];

        // Needle variants: 0 = folded form, 1 = "x"-suffixed, 2 = "x"-prefixed, 3 = folded twice
        for (std::size_t variant = 0; variant < 4; ++variant) {
            std::size_t needle_length = 0;
            if (variant == 2) needle[needle_length++] = 'x';
            std::memcpy(needle + needle_length, entry.folded_utf8, entry.folded_length);
            needle_length += entry.folded_length;
            if (variant == 1) needle[needle_length++] = 'x';
            if (variant == 3) {
                std::memcpy(needle + needle_length, entry.folded_utf8, entry.folded_length);
                needle_length += entry.folded_length;
            }

            for (std::size_t filler_index = 0; filler_index < filler_lengths_count; ++filler_index) {
                for (std::size_t tail_padding = 0; tail_padding < needle_window_max; ++tail_padding) {
                    std::size_t haystack_length = 0;
                    while (haystack_length < filler_lengths[filler_index]) haystack[haystack_length++] = 'o';
                    if (variant == 2) haystack[haystack_length++] = 'x';
                    std::memcpy(haystack + haystack_length, entry.preimage_utf8, entry.preimage_length);
                    haystack_length += entry.preimage_length;
                    if (variant == 3) {
                        std::memcpy(haystack + haystack_length, entry.preimage_utf8, entry.preimage_length);
                        haystack_length += entry.preimage_length;
                    }
                    if (variant == 1) haystack[haystack_length++] = 'x';
                    for (std::size_t i = 0; i < tail_padding; ++i) haystack[haystack_length++] = 'y';

                    check_uncased_search_three_way_(find_base, find_simd, haystack, haystack_length, needle,
                                                    needle_length, "expanding tail find");
                }
            }
        }
    }
}

/**
 *  @brief Differential + ground-truth test for matches whose folded runes cross the boundary
 *      between two adjacent multi-rune-folding codepoints.
 *
 *  The byte-history serial helpers are most fragile when a needle's folded runes begin mid-way
 *  through one expanding codepoint and end mid-way through the next - e.g. needle "sss" sits inside
 *  haystack "ßß" → "ssss", beginning in the first 'ß' and finishing in the second. The preimage /
 *  expanding-tail fuzzers never reproduce this: they pad expansions with ASCII filler, so a folded
 *  run never straddles two expansions. Here we place two multi-rune-folding codepoints back to
 *  back, enumerate every proper sub-run of the combined folded stream that genuinely crosses the
 *  join, and use that sub-run (as folded bytes) as the needle - swept across the 64-byte SIMD chunk
 *  boundary - validated against the fold-subset reference.
 */
inline void check_uncased_search_crossing_(std::vector<uncased_fold_t> const &folds,
                                           sz_kernel_utf8_uncased_search_t find_base,
                                           sz_kernel_utf8_uncased_search_t find_simd) {
    // Codepoints whose fold emits more than one rune, so a needle can slice through the middle of
    // their expansion - ligatures, sharp-s, decomposed accents.
    std::vector<uncased_fold_t> expanders;
    for (uncased_fold_t const &fold : folds)
        if (fold.folded_count >= 2) expanders.push_back(fold);

    std::size_t const filler_lengths[] = {0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 60, 61, 62, 63, 64, 65};
    std::size_t const filler_lengths_count = span_over(filler_lengths).size();

    char haystack[128];
    char needle[32];

    std::size_t const first_stride = sweep_stride(test_run.settings.scale / 10);
    for (std::size_t first_index = 0; first_index < expanders.size(); first_index += first_stride) {
        for (std::size_t second_index = 0; second_index < expanders.size(); ++second_index) {
            // Fold the adjacent pair into a flat rune stream, tagging which source codepoint (0 or
            // 1) produced each folded rune so we keep only the needles that cross the join.
            sz_rune_t folded_runes[6];
            std::array<std::size_t, 6> rune_owner;
            std::size_t folded_total = 0;
            sz_u8_t pair_utf8[8];
            std::size_t pair_length = 0;
            for (std::size_t which = 0; which < 2; ++which) {
                uncased_fold_t const &expander = expanders[which == 0 ? first_index : second_index];
                std::memcpy(pair_utf8 + pair_length, expander.preimage_utf8, expander.preimage_length);
                pair_length += expander.preimage_length;
                for (sz_size_t index = 0; index < expander.folded_count; ++index) {
                    folded_runes[folded_total] = expander.folded_runes[index];
                    rune_owner[folded_total] = which;
                    ++folded_total;
                }
            }

            // Every proper sub-run [start, start + length) that begins in the first codepoint and
            // ends in the second is a needle whose folded runes straddle the expansion boundary.
            for (std::size_t start = 0; start < folded_total; ++start) {
                for (std::size_t length = 1; start + length <= folded_total; ++length) {
                    std::size_t const last = start + length - 1;
                    if (rune_owner[start] != 0 || rune_owner[last] != 1) continue;

                    std::size_t needle_length = 0;
                    for (std::size_t index = 0; index < length; ++index)
                        needle_length += (std::size_t)sz_rune_encode(folded_runes[start + index],
                                                                     (sz_u8_t *)needle + needle_length);

                    for (std::size_t filler_index = 0; filler_index < filler_lengths_count; ++filler_index) {
                        std::size_t haystack_length = 0;
                        while (haystack_length < filler_lengths[filler_index]) haystack[haystack_length++] = 'o';
                        std::memcpy(haystack + haystack_length, pair_utf8, pair_length);
                        haystack_length += pair_length;
                        for (std::size_t tail = 0; tail < 4; ++tail) haystack[haystack_length++] = 'y';

                        check_uncased_search_three_way_(find_base, find_simd, haystack, haystack_length, needle,
                                                        needle_length, "crossing expansion find");
                    }
                }
            }
        }
    }
}

/**
 *  @brief Reference-validated coverage for the rolling-hash (Rabin-Karp) path across expansions.
 *
 *  The short-needle helpers cover needles folding to 1-3 runes; this drives the 4+-rune path with
 *  matches that begin and end mid-expansion. A haystack of repeated expanding codepoints (e.g.
 *  "ßßßß" folds to "ssssssss") is searched for every folded sub-run of 4 or more runes - which
 *  bypasses the short helpers - swept across the 64-byte chunk boundary, each result checked
 *  against the independent fold-subset reference via @c check_uncased_search_three_way_.
 */
inline void check_uncased_search_long_crossing_fuzz_(sz_kernel_utf8_uncased_search_t find_base,
                                                     sz_kernel_utf8_uncased_search_t find_simd) {
    struct folded_rune_t {
        char const *utf8;
        char const *folded;
    };
    folded_rune_t const expanders[] = {
        {"\xC3\x9F", "ss"},      // ß
        {"\xEF\xAC\x80", "ff"},  // ﬀ
        {"\xEF\xAC\x83", "ffi"}, // ﬃ
    };
    std::size_t const fillers[] = {0, 30, 62, 63, 64, 65};
    std::size_t const fillers_count = span_over(fillers).size();

    char haystack[256];
    char needle[64];

    for (folded_rune_t const &expander : expanders) {
        std::size_t const utf8_length = std::strlen(expander.utf8);
        std::size_t const folded_length = std::strlen(expander.folded);
        for (std::size_t copies = 3; copies <= 6; ++copies) {
            char folded_run[64];
            std::size_t folded_total = 0;
            for (std::size_t copy = 0; copy != copies; ++copy)
                for (std::size_t byte = 0; byte != folded_length; ++byte)
                    folded_run[folded_total++] = expander.folded[byte];

            // Every folded sub-run of 4+ runes bypasses the short helpers and lands in the rolling
            // hash, which inside a haystack of `copies` expanders crosses expansion boundaries.
            for (std::size_t needle_length = 4; needle_length <= folded_total; ++needle_length) {
                for (std::size_t start = 0; start + needle_length <= folded_total; ++start) {
                    std::memcpy(needle, folded_run + start, needle_length);
                    for (std::size_t filler_index = 0; filler_index != fillers_count; ++filler_index) {
                        std::size_t haystack_length = 0;
                        while (haystack_length < fillers[filler_index]) haystack[haystack_length++] = 'o';
                        for (std::size_t copy = 0; copy != copies; ++copy) {
                            std::memcpy(haystack + haystack_length, expander.utf8, utf8_length);
                            haystack_length += utf8_length;
                        }
                        for (std::size_t tail = 0; tail != 4; ++tail) haystack[haystack_length++] = 'y';
                        check_uncased_search_three_way_(find_base, find_simd, haystack, haystack_length, needle,
                                                        needle_length, "long crossing expansion find");
                    }
                }
            }
        }
    }
}

/**
 *  @brief The full differential + ground-truth battery for one backend's uncased find.
 *
 *  Runs the fuzzers and the structured adversarial enumerators, fold preimages, expanding tails
 *  and cross-expansion needles, of @p find_simd against the serial baseline and the reference.
 */
inline void check_uncased_search_battery_(split_mix_generator_t &generator, sz_kernel_utf8_uncased_search_t find_simd) {
    sz_kernel_utf8_uncased_search_t const find_serial = sz_utf8_uncased_search_serial;
    std::size_t const queries = scaled_iterations(8000);

    // A miss must zero the length too, as callers read it without checking the match first.
    {
        sz_utf8_uncased_needle_t const prepared = uncased_needle_("zzz", 3);
        sz_cptr_t match = "";
        sz_size_t match_length = 7;
        expect_true(find_simd("Hello, World!", 13, &prepared, &match, &match_length, nullptr) == sz_success_k &&
                    match == STRINGZILLA_NULL_CHAR && match_length == 0);
    }

    // One prepared needle serves every haystack, as search only reads it, and an empty one matches
    // at the start.
    {
        sz_utf8_uncased_needle_t const prepared = uncased_needle_("STRASSE", 7);
        sz_cptr_t match = STRINGZILLA_NULL_CHAR;
        sz_size_t match_length = 0;
        char const first[] = "die Stra\xC3\x9F" //
                             "e";
        expect_true(find_simd(first, 11, &prepared, &match, &match_length, nullptr) == sz_success_k &&
                    match == first + 4 && match_length == 7);
        char const second[] = "a strasse";
        expect_true(find_simd(second, 9, &prepared, &match, &match_length, nullptr) == sz_success_k &&
                    match == second + 2 && match_length == 7);
        sz_utf8_uncased_needle_t const empty = uncased_needle_("", 0);
        expect_true(find_simd(second, 9, &empty, &match, &match_length, nullptr) == sz_success_k && match == second &&
                    match_length == 0);
    }

    check_uncased_search_fuzz_(generator, find_serial, find_simd, sz_utf8_uncased_fold_serial, sz_utf8_seek_serial,
                               sz_utf8_count_serial, 16, 0, queries);
    check_uncased_search_fuzz_(generator, find_serial, find_simd, sz_utf8_uncased_fold_serial, sz_utf8_seek_serial,
                               sz_utf8_count_serial, 32, 0, queries);
    check_uncased_search_fuzz_(generator, find_serial, find_simd, sz_utf8_uncased_fold_serial, sz_utf8_seek_serial,
                               sz_utf8_count_serial, 100, 100, queries);
    check_uncased_search_fuzz_(generator, find_serial, find_simd, sz_utf8_uncased_fold_serial, sz_utf8_seek_serial,
                               sz_utf8_count_serial, 200, 100, queries);
    std::vector<uncased_fold_t> const folds = uncased_folds_();
    check_uncased_search_preimages_(folds, find_serial, find_simd);
    check_uncased_search_tails_(folds, find_serial, find_simd);
    check_uncased_search_crossing_(folds, find_serial, find_simd);
    check_uncased_search_long_crossing_fuzz_(find_serial, find_simd);

    // A long ASCII needle (well past the 32-rune ring buffer and the 3-rune short helpers) drives
    // the pure Rabin-Karp path inside a large random haystack, both where the needle was spliced in
    // (so a match exists) and where it was not (so the not-found path is exercised at scale).
    split_mix_generator_t &random_generator = generator;
    std::uniform_int_distribution<int> letter_distribution(0, 25);
    // The independent reference oracle caps its folded haystack at 512 runes, so the haystack
    // stays under that while the 48-rune needle, past the 32-rune ring buffer, drives Rabin-Karp.
    std::string needle, haystack;
    needle.reserve(48);
    haystack.reserve(400);
    for (std::size_t length = 0; length != 48; ++length)
        needle.push_back((char)('A' + letter_distribution(random_generator)));
    haystack.clear();
    for (std::size_t length = 0; length != 400; ++length)
        haystack.push_back((char)('a' + letter_distribution(random_generator)));

    // The lowercase haystack cannot hold the uppercase needle by chance: the not-found case.
    check_uncased_search_three_way_(find_serial, find_simd, haystack.data(), haystack.size(), needle.data(),
                                    needle.size(), "long ascii needle, not found");

    // Splice the needle near the middle of the haystack so the match exists.
    std::string spliced_haystack = haystack;
    std::size_t const splice_offset = spliced_haystack.size() / 2;
    spliced_haystack.replace(splice_offset, needle.size(), needle);
    check_uncased_search_three_way_(find_serial, find_simd, spliced_haystack.data(), spliced_haystack.size(),
                                    needle.data(), needle.size(), "long ascii needle, with match");
}

/** Known-answer battery for one uncased-order backend: case-insensitive equality, ASCII less and
 *  greater, length-prefix ordering, and 2-byte accented folds (ö = C3 B6, é = C3 A9). */
inline void check_uncased_order_(sz_kernel_utf8_uncased_order_t order) {
    expect_equal(kernel_result<sz_ordering_t>(order, "Hello", 5, "HELLO", 5), sz_equal_k);
    expect_equal(kernel_result<sz_ordering_t>(order, "abc", 3, "abd", 3), sz_less_k);
    expect_equal(kernel_result<sz_ordering_t>(order, "abd", 3, "abc", 3), sz_greater_k);
    expect_equal(kernel_result<sz_ordering_t>(order, "ab", 2, "abc", 3), sz_less_k);
    expect_equal(kernel_result<sz_ordering_t>(order, "sch\xC3\xB6ner", 8, "SCH\xC3\x96NER", 8), sz_equal_k); // 'ö' fold
    expect_equal(kernel_result<sz_ordering_t>(order, "caf\xC3\xA9", 5, "CAF\xC3\x89", 5), sz_equal_k);       // 'é' fold
}

/** Compares the @p reference and @p candidate folds byte-by-byte over a fixed multi-script battery,
 *  @p min_iterations random concatenations of at least @p min_text_length bytes, and the exhaustive
 *  sweep of every valid Unicode codepoint, both in order and shuffled. The candidate is a fold
 *  kernel or anything called like one, such as a device kernel behind staged buffers. */
template <typename candidate_type_>
inline void check_uncased_fold_equivalence_(split_mix_generator_t &generator, sz_kernel_utf8_uncased_fold_t reference,
                                            candidate_type_ const &candidate, sz_size_t min_text_length,
                                            sz_size_t min_iterations) {

    // Output buffers (3x input for worst-case expansion)
    std::vector<char> output_base(min_text_length * 3 + 256);
    std::vector<char> output_simd(min_text_length * 3 + 256);

    auto check = [&](std::string const &text) {
        // Ensure buffers are large enough
        if (output_base.size() < text.size() * 3 + 64) {
            output_base.resize(text.size() * 3 + 64);
            output_simd.resize(text.size() * 3 + 64);
        }

        sz_size_t base_length = kernel_result<sz_size_t>(reference, text.data(), text.size(), output_base.data());
        sz_size_t simd_length = kernel_result<sz_size_t>(candidate, text.data(), text.size(), output_simd.data());

        if (base_length != simd_length) {
            fmt::println(stderr, "Case fold length mismatch: base={}, simd={}, input_length={}", //
                         base_length, simd_length, text.size());
            // Print first divergence
            for (std::size_t i = 0; i < min_of(base_length, simd_length); ++i) {
                if (output_base[i] != output_simd[i]) {
                    fmt::println(stderr, "First byte diff at output[{}]: base=0x{:02X}, simd=0x{:02X}", //
                                 i, (unsigned char)output_base[i], (unsigned char)output_simd[i]);
                    break;
                }
            }
            expect_equal(base_length, simd_length, "Case fold length mismatch");
        }

        for (sz_size_t i = 0; i < base_length; ++i) {
            if (output_base[i] != output_simd[i]) {
                fmt::println(stderr, "Case fold content mismatch at byte {}: base=0x{:02X}, simd=0x{:02X}", //
                             i, (unsigned char)output_base[i], (unsigned char)output_simd[i]);
                // Show context around the mismatch
                std::size_t start = i > 10 ? i - 10 : 0;
                std::size_t end = min_of(i + 10, (std::size_t)base_length);
                std::string_view const base_shown(output_base.data() + start, end - start);
                std::string_view const simd_shown(output_simd.data() + start, end - start);
                fmt::println(stderr, "Base output[{0}..{1}]: {2:02X}\nSIMD output[{0}..{1}]: {3:02X}", start, end,
                             hex_bytes(base_shown), hex_bytes(simd_shown));
                expect_equal(output_base[i], output_simd[i], "Case fold content mismatch");
            }
        }
    };

    // Test content - mix of scripts with case folding rules
    static char const *const utf8_content[] = {
        // ASCII
        "",
        "a",
        "A",
        "hello",
        "HELLO",
        "Hello World",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "abcdefghijklmnopqrstuvwxyz",
        "0123456789",
        // German Eszett (both ß and ẞ fold to "ss")
        "\xC3\x9F", // ß (U+00DF) → ss
        "straße",
        // Latin-1 uppercase (À-Þ range, 2-byte UTF-8 starting with C3)
        "\xC3\x80", // À (U+00C0)
        "\xC3\x89", // É (U+00C9)
        "\xC3\x96", // Ö (U+00D6)
        "\xC3\x9C", // Ü (U+00DC)
        "\xC3\x9E", // Þ (U+00DE)
        // Cyrillic (2-byte UTF-8 starting with D0-D1)
        "\xD0\x90",                                         // А (U+0410)
        "\xD0\x9F",                                         // П (U+041F)
        "\xD0\x9F\xD0\xA0\xD0\x98\xD0\x92\xD0\x95\xD0\xA2", // ПРИВЕТ
        "\xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82", // привет
        // Cyrillic Special
        "\xD0\x81", // Ё
        "\xD1\x91", // ё
        "\xD0\x84", // Є
        "\xD1\x94", // є
        "\xD0\x87", // Ї
        "\xD1\x97", // ї
        // Greek (2-byte UTF-8 starting with CE-CF)
        "\xCE\x91",                                         // Α (U+0391)
        "\xCE\xA9",                                         // Ω (U+03A9)
        "\xCE\x95\xCE\xBB\xCE\xBB\xCE\xAC\xCE\xB4\xCE\xB1", // Ελλάδα
        // Armenian (2-byte UTF-8 starting with D4-D5)
        "\xD4\xB1", // Ա (U+0531)
        "\xD5\x80", // Հ (U+0540)
        // Mixed content
        "Hello \xD0\x9C\xD0\xB8\xD1\x80!",      // Hello Мир!
        "Caf\xC3\xA9 \xCE\xB1\xCE\xB2\xCE\xB3", // Café αβγ
        // Georgian uppercase (3-byte UTF-8: E1 82 A0-BF, E1 83 80-85/87/8D)
        // These fold to lowercase Mkhedruli (E2 B4 XX)
        "\xE1\x82\xA0",                         // Ⴀ (U+10A0) → ა (U+2D00)
        "\xE1\x82\xB0",                         // Ⴐ (U+10B0) → ⴐ (U+2D10)
        "\xE1\x83\x80",                         // Ⴠ (U+10C0) → ⴠ (U+2D20)
        "\xE1\x83\x85",                         // Ⴥ (U+10C5) → ⴥ (U+2D25)
        "\xE1\x82\xA0\xE1\x82\xA1\xE1\x82\xA2", // ႠႡႢ → ⴀⴁⴂ
        "\xE1\x83\x90\xE1\x83\x91\xE1\x83\x92", // ა ბ გ (lowercase, no change)
        // Georgian mixed with ASCII (tests fast-path interaction)
        ("Hello \xE1\x82\xA0\xE1\x82\xA1 World"),          // Hello ႠႡ World
        ("ABC\xE1\x82\xA0\xE1\x82\xA1\xE1\x82\xA2" "DEF"), // ABCႠႡႢdef
        // Emojis (no case folding, should pass through)
        "\xF0\x9F\x98\x80",             // 😀
        "Hello \xF0\x9F\x8C\x8D World", // Hello 🌍 World
    };

    std::size_t const content_count = span_over(utf8_content).size();
    std::uniform_int_distribution<std::size_t> content_dist(0, content_count - 1);

    // First, test all the fixed strings
    for (std::size_t i = 0; i < content_count; ++i) { check(utf8_content[i]); }

    // Generate and test many random strings
    for (std::size_t iteration = 0; iteration < min_iterations; ++iteration) {
        std::string text;

        // Build up a random string of at least `min_text_length` bytes
        while (text.size() < min_text_length) {
            std::size_t content_index = content_dist(generator);
            text.append(utf8_content[content_index]);
        }
        check(text);
    }

    // Sweep the valid Unicode codepoints, first in order (0x0..0x10FFFF), then shuffled, so one
    // fold differential drives both the structured strings and the whole-codepoint enumeration.
    std::size_t const codepoint_stride = sweep_stride(test_run.settings.scale / 10);
    std::vector<sz_rune_t> all_runes;
    all_runes.reserve(0x110000 / codepoint_stride);
    for (sz_rune_t codepoint = 0; codepoint <= 0x10FFFF; codepoint += codepoint_stride) {
        if (codepoint >= 0xD800 && codepoint <= 0xDFFF) continue; // Skip surrogates
        all_runes.push_back(codepoint);
    }

    std::vector<char> input_buffer(all_runes.size() * 4); // Max UTF-8 size is 4 bytes per rune
    std::size_t const sweep_iterations = scaled_iterations(6);
    for (std::size_t iteration = 0; iteration < sweep_iterations; ++iteration) {
        if (iteration > 0) std::shuffle(all_runes.begin(), all_runes.end(), generator);

        char *write_cursor = input_buffer.data();
        for (sz_rune_t codepoint : all_runes) write_cursor += sz_rune_encode(codepoint, (sz_u8_t *)write_cursor);
        std::string const text(input_buffer.data(), (std::size_t)(write_cursor - input_buffer.data()));
        check(text);
    }
}

/**
 *  @brief Closure property of the case-invariant classifier over the Unicode fold table.
 *
 *  A rune may be treated as case-invariant only if no uncased match can start or hide inside it.
 *  That demands two closures over the fold table: every preimage with a non-identity fold
 *  participates in case, and every rune @b emitted by such a fold can appear inside a folded
 *  expansion (like 'ʾ' U+02BE inside 'ẚ' → "aʾ"), so neither may be invariant.
 *  Fully generative: a Unicode table update re-derives the expected set automatically.
 */
inline void check_uncased_invariant_reference_() {
    auto const cased = [](sz_rune_t rune) {
        sz_u8_t utf8[4];
        sz_size_t const length = (sz_size_t)sz_rune_encode(rune, utf8);
        return kernel_result<sz_cptr_t>(sz_utf8_find_cased_serial, (sz_cptr_t)utf8, length) != nullptr;
    };
    for (uncased_fold_t const &fold : uncased_folds_()) {
        if (!cased(fold.preimage)) {
            fmt::println(stderr, "Fold preimage U+{:04X} is wrongly classified as case-invariant", fold.preimage);
            expect_true(false, "Fold preimages must not be case-invariant");
        }

        for (sz_size_t index = 0; index < fold.folded_count; ++index) {
            if (!cased(fold.folded_runes[index])) {
                fmt::println(stderr,
                             "Fold output U+{:04X} (from preimage U+{:04X}) is wrongly classified as case-invariant",
                             fold.folded_runes[index], fold.preimage);
                expect_true(false, "Fold outputs must not be case-invariant");
            }
        }
    }
}

/**
 *  @brief Known answers for one uncased backend on hand-verifiable inputs.
 *
 *  Search, fold, order and the cased-rune finder, each against a hand-derived ground truth, so a
 *  regression that the serial-vs-SIMD agreement tests would miss - because both share a wrong
 *  constant - is still caught.
 */
inline void check_utf8_uncased_unit_(utf8_uncased_kernels_t kernels) {
    // "world" matches case-insensitively in "Hello World" at offset 6, length 5.
    char const *greeting = "Hello World";
    check_uncased_search_unit_(kernels.search, greeting, (sz_size_t)std::strlen(greeting), "world", 5, 6, 5);

    // 'ß' (U+00DF, C3 9F) folds to "ss", so the needle "SS" matches the whole 'ß' of "ßfox".
    char const *sharp_s = "\xC3\x9F" "fox"; // The split ends the hex escape before the 'f' of "fox"
    check_uncased_search_unit_(kernels.search, sharp_s, (sz_size_t)std::strlen(sharp_s), "SS", 2, 0, 2);

    // "HeLLo" folds to "hello", and 'ß' (U+00DF) to "ss".
    check_uncased_fold_unit_(kernels.fold, "HeLLo", 5, "hello");
    check_uncased_fold_unit_(kernels.fold, "\xC3\x9F", 2, "ss");

    check_uncased_order_(kernels.order);

    // "价格 123" is caseless (CJK + digits + space), so no rune participates in case, while "123Abc"
    // has its first cased codepoint 'A' at byte offset 3.
    char const *caseless = "\xE4\xBB\xB7\xE6\xA0\xBC 123"; // "价格 123"
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_cased, caseless, (sz_size_t)std::strlen(caseless)),
                 STRINGZILLA_NULL_CHAR);
    char const *mixed = "123Abc";
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_cased, mixed, (sz_size_t)std::strlen(mixed)), mixed + 3);

    // A cased rune hiding behind a caseless prefix longer than any SIMD front's block: sixteen
    // emojis (64 bytes) then 'a'. Regression vector for the serial-bail call that rescanned the
    // proven-caseless prefix instead of the remaining suffix and reported the string caseless.
    std::string deep_cased;
    for (std::size_t i = 0; i < 16; ++i) deep_cased += "\xF0\x9F\x98\x80"; // "😀"
    deep_cased += 'a';
    expect_equal(kernel_result<sz_cptr_t>(kernels.find_cased, deep_cased.data(), (sz_size_t)deep_cased.size()),
                 deep_cased.data() + 64);
}

/** Holds one uncased backend to the serial one: the fold differential and the full find battery,
 *  paired so their coverage stays in lockstep. */
inline void check_utf8_uncased_equivalence_(split_mix_generator_t &generator, utf8_uncased_kernels_t kernels) {
    check_uncased_fold_equivalence_(generator, sz_utf8_uncased_fold_serial, kernels.fold, 4000,
                                    scaled_iterations(1200));
    check_uncased_search_battery_(generator, kernels.search);
}

/**
 *  @brief Feeds invalid UTF-8 through one backend's fold, search and cased-rune finder, asserting
 *      each survives and the fold writes nothing past its guarded destination.
 *
 *  Outputs are arbitrary off-contract, so only the fold length is checked, against 3 × length + 4:
 *  a truncated multi-byte tail can mis-decode into one rune of up to 4 bytes past the 3× expansion
 *  the contract documents.
 */
inline void check_utf8_uncased_safety_(split_mix_generator_t &generator, utf8_uncased_kernels_t kernels) {
    // Short valid needle: the folds of 'ﬅ' and 'ﬆ' collapse onto it
    sz_utf8_uncased_needle_t const prepared = uncased_needle_("st", 2);

    auto check = [&](char const *input, std::size_t input_length) {
        // A canary-guarded fold output buffer catches any write past the documented bound, as the
        // helper asserts the flanking guards survive the call.
        std::size_t const output_bound = input_length * 3 + 4;
        with_guarded_buffer_(output_bound, [&](sz_ptr_t output, std::size_t length) {
            sz_size_t folded_length = kernel_result<sz_size_t>(kernels.fold, input, input_length, output);
            if (folded_length > length) {
                fmt::println(stderr, "Fold of invalid input returned {} bytes for {} input bytes",
                             (std::size_t)folded_length, input_length);
                print_utf8_test_bytes_("input", {input, input_length});
                expect_true(false, "Fold output must stay within 3x the input length plus one mis-decoded rune");
            }
        });
        // The classifier and the finder return arbitrary verdicts on garbage, and must only survive
        kernel_result<sz_cptr_t>(kernels.find_cased, input, input_length);
        sz_cptr_t match = STRINGZILLA_NULL_CHAR;
        sz_size_t match_length = 0;
        expect_equal(kernels.search(input, input_length, &prepared, &match, &match_length, nullptr), sz_success_k);
    };

    for_each_adversarial_utf8_input_(generator, scaled_iterations(10000), check);
}

#pragma endregion UTF8 Uncased

} // namespace ashvardanian::stringzilla::test

#endif // STRINGZILLA_TEST_CROSS_HPP_
