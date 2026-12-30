/**
 *  @file cpp/stringzilla/strings_verbs.hpp
 *  @author Ash Vardanian
 *  @date March 28, 2025
 *  @brief Verbs over columns of strings and byte look-ups, through the dispatch points of
 *      @c strings.h and the column twins of @c find.h, @c hash.h and @c utf8_runes.h.
 */
#ifndef STRINGZILLA_STRINGS_VERBS_HPP_
#define STRINGZILLA_STRINGS_VERBS_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include "stringzilla/find.h"       // `sz_find_strings_best`
#include "stringzilla/hash.h"       // `sz_hash_strings_best`
#include "stringzilla/memory.h"     // `sz_memory_copy_best`
#include "stringzilla/strings.h"    // `sz_strings_to_tape_best`, `sz_strings_split_best`, `sz_strings_join_best`
#include "stringzilla/utf8_runes.h" // `sz_utf8_count_strings_best`

#include "stringzilla/strings.hpp" // `strings`

#include "stringzilla/devices.hpp" // `stream`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief Finds @p needle in every string, like a @c LIKE '%needle%' filter over a column.
 *  @param[in] strings The column to search.
 *  @param[in] needle The substring to find.
 *  @param[out] positions The offset of each string's first match, or @c STRINGZILLA_SIZE_MAX.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_find_strings_best
 *
 *  @par Statuses:
 *  - @c unexpected_dimensions_k @p positions is too short.
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t find_strings(strings_view_t strings, string_view_t needle, std::span<std::size_t> positions,
                      stream<vendor_> const &stream = {}) noexcept {
    if (positions.size() < strings.size()) return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(sz_find_strings_best(&strings.raw, nullptr, strings.size(), needle.data(),
                                                      needle.size(), positions.data(), stream.capabilities(),
                                                      stream.get()));
}

/**
 *  @brief Hashes every string under one @p seed, each as @c sz::hash would.
 *  @sa sz_hash_strings_best
 *
 *  @par Statuses:
 *  - @c unexpected_dimensions_k @p hashes is too short.
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t hash_strings(strings_view_t strings, std::span<u64_t> hashes, u64_t seed = 0,
                      stream<vendor_> const &stream = {}) noexcept {
    if (hashes.size() < strings.size()) return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(sz_hash_strings_best(&strings.raw, nullptr, strings.size(), seed, hashes.data(),
                                                      stream.capabilities(), stream.get()));
}

/**
 *  @brief Validates every string as UTF-8 and, unless @p runes is empty, counts its runes.
 *  @param[in] strings The column to validate.
 *  @param[out] runes Empty, or each string's runes, unspecified from the first ill-formed one.
 *  @param[out] malformed_index The first ill-formed string, or the column size if none is.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_utf8_count_strings_best
 *
 *  @par Statuses:
 *  - @c invalid_utf8_k A string is ill-formed.
 *  - @c unexpected_dimensions_k @p runes is too short.
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t utf8_count_strings(strings_view_t strings, std::span<std::size_t> runes, std::size_t &malformed_index,
                            stream<vendor_> const &stream = {}) noexcept {
    if (!runes.empty() && runes.size() < strings.size()) return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(sz_utf8_count_strings_best(&strings.raw, nullptr, strings.size(),
                                                            runes.empty() ? nullptr : runes.data(), &malformed_index,
                                                            stream.capabilities(), stream.get()));
}

/**
 *  @brief Writes every string into a NUL-padded row of @p width bytes, truncating longer ones.
 *  @return The length of the longest string, to retry with wider rows, or
 *      @c unexpected_dimensions_k when @p rows holds fewer rows than the column has strings.
 *  @sa sz_strings_to_rows_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
expected<std::size_t> strings_to_rows(strings_view_t strings, std::span<char> rows, std::size_t width,
                                      stream<vendor_> const &stream = {}) noexcept {
    if (strings.size() && rows.size() / strings.size() < width) return {0, status_t::unexpected_dimensions_k};
    sz_strings_rows_t const destination {.data = rows.data(), .stride = width, .width = width};
    sz_size_t longest = 0;
    sz_status_t const status = sz_strings_to_rows_best(&strings.raw, nullptr, strings.size(), &destination, &longest,
                                                       stream.capabilities(), stream.get());
    return {longest, static_cast<status_t>(status)};
}

/** The bytes between the first and the last of the <tt>count + 1</tt> tape @p offsets, copied in
 *  order on the device @p stream, which it joins. */
template <std::integral offset_type_, sz_capability_t vendor_>
expected<std::size_t> tape_bytes_(offset_type_ const *offsets, std::size_t count,
                                  stream<vendor_> const &stream) noexcept {
    offset_type_ first = 0, last = 0;
    sz_status_t status = sz_memory_copy_best(&first, offsets, sizeof(first), stream.capabilities(), stream.get());
    if (status != sz_success_k) return {0, static_cast<status_t>(status)};
    status = sz_memory_copy_best(&last, offsets + count, sizeof(last), stream.capabilities(), stream.get());
    sz_status_t const joined = sz_stream_synchronize_best(stream.capabilities(), stream.get());
    if (status == sz_success_k) status = joined;
    return {status == sz_success_k ? static_cast<std::size_t>(last - first) : 0, static_cast<status_t>(status)};
}

/** The input bytes of @p strings, a tape's offsets read in order on a device @p stream. */
template <sz_capability_t vendor_>
expected<std::size_t> strings_bytes_(strings_view_t strings, stream<vendor_> const &stream) noexcept {
    sz_strings_view_t const &raw = strings.raw;
    if (strings.empty()) return {0, status_t::success_k};
    if (stream.get() && raw.layout == sz_strings_u64_tape_k)
        return tape_bytes_(raw.data.u64_tape.offsets, strings.size(), stream);
    if (stream.get() && raw.layout == sz_strings_u32_tape_k)
        return tape_bytes_(raw.data.u32_tape.offsets, strings.size(), stream);
    if (raw.layout != sz_strings_accessor_k)
        return {sz_strings_view_offset_(&raw, strings.size()) - sz_strings_view_offset_(&raw, 0), status_t::success_k};
    std::size_t bytes = 0;
    for (string_view_t const string : strings) bytes = sz_size_saturating_add(bytes, string.size());
    return {bytes, status_t::success_k};
}

/** Fills @p column with a tape of @p count strings and @p payload_capacity bytes from its own
 *  allocator, then runs @p verb over it with scratch of the @p workspace shape in device memory and
 *  the malformed word on the stack, or in pinned memory for a device @p stream, which it joins
 *  before reading them; a failed call leaves @p column empty. */
template <typename allocator_type_, typename verb_type_, sz_capability_t vendor_>
status_t write_tape_(strings<allocator_type_> &column, std::size_t count, std::size_t payload_capacity,
                     sz_workspace_t const &workspace, std::size_t &malformed_index, stream<vendor_> const &stream,
                     verb_type_ &&verb) noexcept {
    status_t const written = with_allocator_(column.allocator, [&](sz_allocator_t &output) -> sz_status_t {
        sz_strings_span_t &tape = column.raw;
        sz_status_t const allocated = sz_strings_span_allocate(&tape, count, payload_capacity, &output,
                                                               stream.capabilities(), stream.get());
        if (allocated != sz_success_k) return allocated;

        sz_allocator_t reports {};
        sz_size_t stack_word = count;
        sz_size_t *malformed = &stack_word;
        if (stream.get()) {
            sz_status_t const status = sz_allocator_init_pinned_best(&reports, stream.capabilities());
            if (status != sz_success_k) return status;
            malformed = static_cast<sz_size_t *>(reports.allocate(sizeof(stack_word), reports.handle, stream.get()));
            if (!malformed) return sz_bad_alloc_k;
        }
        *malformed = count;
        sz_allocator_t scratch_policy {};
        std::size_t const scratch_bytes = workspace.device.smallest_bytes;
        void *scratch = nullptr;
        sz_status_t status = scratch_bytes ? sz_allocator_init_device_best(&scratch_policy, stream.capabilities())
                                           : sz_success_k;
        if (status == sz_success_k && scratch_bytes) {
            scratch = scratch_policy.allocate(scratch_bytes, scratch_policy.handle, stream.get());
            if (!scratch) status = sz_bad_alloc_k;
        }
        if (status == sz_success_k) {
            status = verb(tape, malformed, scratch, scratch_bytes);
            if (stream.get()) {
                sz_status_t const joined = sz_stream_synchronize_best(stream.capabilities(), stream.get());
                if (status == sz_success_k) status = joined;
            }
        }
        if (scratch) scratch_policy.free(scratch, scratch_bytes, scratch_policy.handle, stream.get());
        if (status == sz_success_k || status == sz_invalid_utf8_k) malformed_index = *malformed;
        // A device reports a malformed string through the index alone.
        if (status == sz_success_k && malformed_index < count) status = sz_invalid_utf8_k;
        if (stream.get()) reports.free(malformed, sizeof(stack_word), reports.handle, stream.get());
        return status;
    });
    if (failed(written)) column = strings<allocator_type_>(column.allocator);
    return written;
}

/**
 *  @brief The payload and the workspace @c strings_to_tape takes for up to @p count strings of
 *      @p bytes together, from those sizes alone, never joining @p stream.
 *
 *  @sa sz_strings_to_tape_workspace_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
expected<sz_workspace_t> strings_to_tape_workspace(std::size_t count, std::size_t bytes, std::size_t &payload_capacity,
                                                   stream<vendor_> const &stream = {}) noexcept {
    expected<sz_workspace_t> sized {{}, status_t::success_k};
    sized.status = static_cast<status_t>(sz_strings_to_tape_workspace_best(
        count, bytes, &payload_capacity, &sized.value, stream.capabilities(), stream.get()));
    return sized;
}

/**
 *  @brief Copies every string, whatever the layout, into the caller's @p tape: every offset, as the
 *      bytes the strings before it need, and the bytes of those ending within its payload, so
 *      <tt>offsets[size]</tt> past @c payload_bytes asks for a retry with that many bytes.
 *  @param[in] strings The strings to gather.
 *  @param[in,out] tape Blocks for at least as many strings, in the offsets width it names.
 *  @param[in] workspace At least the @c device.smallest_bytes of @c strings_to_tape_workspace,
 *      device-reachable on a device, untouched by other calls until this one ends.
 *  @param[in] stream The calling CPU thread by default, or a device to run on, which
 *      the call only enqueues on.
 *  @sa sz_strings_to_tape_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_to_tape(strings_view_t strings, sz_strings_span_t const &tape, std::span<byte_t> workspace,
                         stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_strings_to_tape_best(&strings.raw, nullptr, strings.size(), &tape, workspace.data(),
                                                         workspace.size_bytes(), stream.capabilities(), stream.get()));
}

/**
 *  @brief Copies every string into one tape, whatever the layout, with the sizes that
 *      @c strings_to_tape_workspace reports.
 *  @param[in] strings The strings to gather.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @note On a GPU it joins @p stream; the overload over a caller tape only enqueues.
 *  @note A GPU @p stream needs an @p allocator its device reaches, like a @c cuda_pinned_allocator.
 *  @sa sz_strings_to_tape_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_to_tape(strings_view_t strings, allocator_type_ allocator = {},
                                                   stream<vendor_> const &stream = {}) noexcept {
    stringzilla::strings<allocator_type_> column(allocator);
    std::size_t payload_capacity = 0, malformed_index = 0;
    auto const [input_bytes, input_status] = strings_bytes_(strings, stream);
    if (failed(input_status)) return {std::move(column), input_status};
    auto const [workspace, status] = strings_to_tape_workspace(strings.size(), input_bytes, payload_capacity, stream);
    if (failed(status)) return {std::move(column), status};
    status_t const written = write_tape_(
        column, strings.size(), payload_capacity, workspace, malformed_index, stream,
        [&](sz_strings_span_t const &tape, sz_size_t *, void *scratch, sz_size_t scratch_bytes) {
            return sz_strings_to_tape_best(&strings.raw, nullptr, strings.size(), &tape, scratch, scratch_bytes,
                                           stream.capabilities(), stream.get());
        });
    return {std::move(column), written};
}

/**
 *  @brief The payload and the workspace @c strings_escape takes for up to @p count strings of
 *      @p bytes together escaped for @p kind, from those sizes alone, never joining @p stream.
 *
 *  @sa sz_strings_escape_workspace_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
expected<sz_workspace_t> strings_escape_workspace(std::size_t count, std::size_t bytes, sz_escape_kind_t kind,
                                                  std::size_t &payload_capacity,
                                                  stream<vendor_> const &stream = {}) noexcept {
    expected<sz_workspace_t> sized {{}, status_t::success_k};
    sized.status = static_cast<status_t>(sz_strings_escape_workspace_best(
        count, bytes, kind, &payload_capacity, &sized.value, stream.capabilities(), stream.get()));
    return sized;
}

/**
 *  @brief Escapes every string for @p kind, like JSON or CSV, into the caller's @p tape.
 *  @param[in] strings The column to escape.
 *  @param[in] kind The escaping to apply.
 *  @param[in,out] tape Blocks for at least as many strings, in the offsets width it names.
 *  @param[in] workspace At least the @c device.smallest_bytes of @c strings_escape_workspace.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_strings_escape_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_escape(strings_view_t strings, sz_escape_kind_t kind, sz_strings_span_t const &tape,
                        std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_strings_escape_best(&strings.raw, nullptr, strings.size(), kind, &tape,
                                                        workspace.data(), workspace.size_bytes(), stream.capabilities(),
                                                        stream.get()));
}

/**
 *  @brief Escapes every string for @p kind, like JSON or CSV, sized by @c strings_escape_workspace.
 *  @param[in] strings The column to escape.
 *  @param[in] kind The escaping to apply.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @note On a GPU it joins @p stream; the overload over a caller tape only enqueues.
 *  @note A GPU @p stream needs an @p allocator its device reaches, like a @c cuda_pinned_allocator.
 *  @sa sz_strings_escape_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_escape(strings_view_t strings, sz_escape_kind_t kind,
                                                  allocator_type_ allocator = {},
                                                  stream<vendor_> const &stream = {}) noexcept {
    stringzilla::strings<allocator_type_> column(allocator);
    std::size_t payload_capacity = 0, malformed_index = 0;
    auto const [input_bytes, input_status] = strings_bytes_(strings, stream);
    if (failed(input_status)) return {std::move(column), input_status};
    auto const [workspace, status] = strings_escape_workspace(strings.size(), input_bytes, kind, payload_capacity,
                                                              stream);
    if (failed(status)) return {std::move(column), status};
    status_t const written = write_tape_(
        column, strings.size(), payload_capacity, workspace, malformed_index, stream,
        [&](sz_strings_span_t const &tape, sz_size_t *, void *scratch, sz_size_t scratch_bytes) {
            return sz_strings_escape_best(&strings.raw, nullptr, strings.size(), kind, &tape, scratch, scratch_bytes,
                                          stream.capabilities(), stream.get());
        });
    return {std::move(column), written};
}

/**
 *  @brief The payload and the workspace @c strings_unescape takes for up to @p count strings of
 *      @p bytes together, from those sizes alone, never joining @p stream.
 *
 *  @sa sz_strings_unescape_workspace_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
expected<sz_workspace_t> strings_unescape_workspace(std::size_t count, std::size_t bytes, std::size_t &payload_capacity,
                                                    stream<vendor_> const &stream = {}) noexcept {
    expected<sz_workspace_t> sized {{}, status_t::success_k};
    sized.status = static_cast<status_t>(sz_strings_unescape_workspace_best(
        count, bytes, &payload_capacity, &sized.value, stream.capabilities(), stream.get()));
    return sized;
}

/**
 *  @brief Unescapes every string from @p kind into the caller's @p tape.
 *  @param[in] strings The column to unescape.
 *  @param[in] kind The escaping to undo, like JSON or CSV.
 *  @param[in,out] tape Blocks for at least as many strings, in the offsets width it names.
 *  @param[out] malformed_index The first malformed string, or the column size if none is, in stream
 *      order and device-reachable on a device; it and every later string are left empty.
 *  @param[in] workspace At least the @c device.smallest_bytes of @c strings_unescape_workspace.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_strings_unescape_best
 *
 *  @par Statuses:
 *  - @c invalid_utf8_k On the CPU, a malformed string; a device only writes @p malformed_index.
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_unescape(strings_view_t strings, sz_escape_kind_t kind, sz_strings_span_t const &tape,
                          std::size_t &malformed_index, std::span<byte_t> workspace,
                          stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_strings_unescape_best(&strings.raw, nullptr, strings.size(), kind, &tape,
                                                          &malformed_index, workspace.data(), workspace.size_bytes(),
                                                          stream.capabilities(), stream.get()));
}

/**
 *  @brief Unescapes every string from @p kind, sized by @c strings_unescape_workspace.
 *  @param[in] strings The column to unescape.
 *  @param[in] kind The escaping to undo, like JSON or CSV.
 *  @param[out] malformed_index The first malformed string, or the column size if none is.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @note On a GPU it joins @p stream; the overload over a caller tape only enqueues.
 *  @note A GPU @p stream needs an @p allocator its device reaches, like a @c cuda_pinned_allocator.
 *  @sa sz_strings_unescape_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_unescape(strings_view_t strings, sz_escape_kind_t kind,
                                                    std::size_t &malformed_index, allocator_type_ allocator = {},
                                                    stream<vendor_> const &stream = {}) noexcept {
    stringzilla::strings<allocator_type_> column(allocator);
    std::size_t payload_capacity = 0;
    auto const [input_bytes, input_status] = strings_bytes_(strings, stream);
    if (failed(input_status)) return {std::move(column), input_status};
    auto const [workspace, status] = strings_unescape_workspace(strings.size(), input_bytes, payload_capacity, stream);
    if (failed(status)) return {std::move(column), status};
    status_t const written = write_tape_(
        column, strings.size(), payload_capacity, workspace, malformed_index, stream,
        [&](sz_strings_span_t const &tape, sz_size_t *malformed, void *scratch, sz_size_t scratch_bytes) {
            return sz_strings_unescape_best(&strings.raw, nullptr, strings.size(), kind, &tape, malformed, scratch,
                                            scratch_bytes, stream.capabilities(), stream.get());
        });
    return {std::move(column), written};
}

/**
 *  @brief The payload and the workspace @c strings_lookup takes for up to @p count strings of
 *      @p bytes together, from those sizes alone, never joining @p stream.
 *
 *  @sa sz_strings_lookup_workspace_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
expected<sz_workspace_t> strings_lookup_workspace(std::size_t count, std::size_t bytes, std::size_t &payload_capacity,
                                                  stream<vendor_> const &stream = {}) noexcept {
    expected<sz_workspace_t> sized {{}, status_t::success_k};
    sized.status = static_cast<status_t>(sz_strings_lookup_workspace_best(count, bytes, &payload_capacity, &sized.value,
                                                                          stream.capabilities(), stream.get()));
    return sized;
}

/**
 *  @brief Maps every byte of every string through @p table into the caller's @p tape, or in place
 *      when @p strings views that very tape.
 *  @param[in] strings The column to map.
 *  @param[in] table The byte every byte becomes.
 *  @param[in,out] tape Blocks for at least as many strings, in the offsets width it names.
 *  @param[in] workspace At least the @c device.smallest_bytes of @c strings_lookup_workspace.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_strings_lookup_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_lookup(strings_view_t strings, look_up_table_t const &table, sz_strings_span_t const &tape,
                        std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_strings_lookup_best(&strings.raw, nullptr, strings.size(), table.raw(), &tape,
                                                        workspace.data(), workspace.size_bytes(), stream.capabilities(),
                                                        stream.get()));
}

/**
 *  @brief Maps every byte of every string through @p table, like @c tolower does, sized by
 *      @c strings_lookup_workspace.
 *  @param[in] strings The column to map.
 *  @param[in] table The byte every byte becomes.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @note On a GPU it joins @p stream; the overload over a caller tape only enqueues.
 *  @note A GPU @p stream needs an @p allocator its device reaches, like a @c cuda_pinned_allocator.
 *  @sa sz_strings_lookup_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_lookup(strings_view_t strings, look_up_table_t const &table,
                                                  allocator_type_ allocator = {},
                                                  stream<vendor_> const &stream = {}) noexcept {
    stringzilla::strings<allocator_type_> column(allocator);
    std::size_t payload_capacity = 0, malformed_index = 0;
    auto const [input_bytes, input_status] = strings_bytes_(strings, stream);
    if (failed(input_status)) return {std::move(column), input_status};
    auto const [workspace, status] = strings_lookup_workspace(strings.size(), input_bytes, payload_capacity, stream);
    if (failed(status)) return {std::move(column), status};
    status_t const written = write_tape_(
        column, strings.size(), payload_capacity, workspace, malformed_index, stream,
        [&](sz_strings_span_t const &tape, sz_size_t *, void *scratch, sz_size_t scratch_bytes) {
            return sz_strings_lookup_best(&strings.raw, nullptr, strings.size(), table.raw(), &tape, scratch,
                                          scratch_bytes, stream.capabilities(), stream.get());
        });
    return {std::move(column), written};
}

/**
 *  @brief The payload and the workspace @c strings_normalize takes for up to @p count strings of
 *      @p bytes together brought into @p form, from those sizes alone, never joining @p stream.
 *
 *  @sa sz_strings_normalize_workspace_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
expected<sz_workspace_t> strings_normalize_workspace(std::size_t count, std::size_t bytes, sz_normal_form_t form,
                                                     std::size_t &payload_capacity,
                                                     stream<vendor_> const &stream = {}) noexcept {
    expected<sz_workspace_t> sized {{}, status_t::success_k};
    sized.status = static_cast<status_t>(sz_strings_normalize_workspace_best(
        count, bytes, form, &payload_capacity, &sized.value, stream.capabilities(), stream.get()));
    return sized;
}

/**
 *  @brief Brings every string into the Unicode @p form, like NFC, into the caller's @p tape.
 *  @param[in] strings The column to normalize.
 *  @param[in] form The form to bring it into.
 *  @param[in,out] tape Blocks for at least as many strings, in the offsets width it names.
 *  @param[in] workspace At least the @c device.smallest_bytes of @c strings_normalize_workspace,
 *      and on the CPU, under that query's payload, room for the longest string's worst case.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_strings_normalize_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_normalize(strings_view_t strings, sz_normal_form_t form, sz_strings_span_t const &tape,
                           std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_strings_normalize_best(&strings.raw, nullptr, strings.size(), form, &tape,
                                                           workspace.data(), workspace.size_bytes(),
                                                           stream.capabilities(), stream.get()));
}

/**
 *  @brief Brings every string into the Unicode @p form, like NFC, sized by
 *      @c strings_normalize_workspace.
 *  @param[in] strings The column to normalize.
 *  @param[in] form The form to bring it into.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @note On a GPU it joins @p stream; the overload over a caller tape only enqueues.
 *  @note A GPU @p stream needs an @p allocator its device reaches, like a @c cuda_pinned_allocator.
 *  @sa sz_strings_normalize_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_normalize(strings_view_t strings, sz_normal_form_t form,
                                                     allocator_type_ allocator = {},
                                                     stream<vendor_> const &stream = {}) noexcept {
    stringzilla::strings<allocator_type_> column(allocator);
    std::size_t payload_capacity = 0, malformed_index = 0;
    auto const [input_bytes, input_status] = strings_bytes_(strings, stream);
    if (failed(input_status)) return {std::move(column), input_status};
    auto const [workspace, status] = strings_normalize_workspace(strings.size(), input_bytes, form, payload_capacity,
                                                                 stream);
    if (failed(status)) return {std::move(column), status};
    status_t const written = write_tape_(
        column, strings.size(), payload_capacity, workspace, malformed_index, stream,
        [&](sz_strings_span_t const &tape, sz_size_t *, void *scratch, sz_size_t scratch_bytes) {
            return sz_strings_normalize_best(&strings.raw, nullptr, strings.size(), form, &tape, scratch, scratch_bytes,
                                             stream.capabilities(), stream.get());
        });
    return {std::move(column), written};
}

/**
 *  @brief Writes row r of @p columns as
 *      <tt>frames[0] + columns[0][r] + frames[1] + … + frames[n]</tt>, with @p between between rows,
 *      like CSV lines or JSON arrays.
 *  @sa sz_strings_join_best
 *
 *  @par Statuses:
 *  - @c unexpected_dimensions_k Uneven columns or @p frames is not one longer.
 */
template <a_host_accessible_allocator allocator_type_ = std::allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<string<allocator_type_>> strings_join(std::span<sz_strings_view_t const> columns,
                                               std::span<sz_string_view_t const> frames, string_view_t between,
                                               allocator_type_ allocator = {},
                                               stream<vendor_> const &stream = {}) noexcept {
    string<allocator_type_> joined(allocator);
    sz_size_t const rows = columns.empty() ? 0 : columns.front().count;
    if (frames.size() != columns.size() + 1) return {std::move(joined), status_t::unexpected_dimensions_k};
    for (sz_strings_view_t const &column : columns)
        if (column.count != rows) return {std::move(joined), status_t::unexpected_dimensions_k};

    sz_string_view_t const separator {between.data(), between.size()};
    sz_size_t length = 0;
    status_t status = static_cast<status_t>(sz_strings_join_best(columns.data(), columns.size(), rows, frames.data(),
                                                                 separator, nullptr, &length, stream.capabilities(),
                                                                 stream.get()));
    if (failed(status)) return {std::move(joined), status};
    status_t const resized = joined.resize_and_overwrite(length, [&](char *output, std::size_t) {
        status = static_cast<status_t>(sz_strings_join_best(columns.data(), columns.size(), rows, frames.data(),
                                                            separator, output, &length, stream.capabilities(),
                                                            stream.get()));
        return length;
    });
    if (failed(resized)) status = resized;
    return {std::move(joined), status};
}

/**
 *  @brief Joins every string with @p between into one, like Python's <tt>str.join</tt>.
 *  @sa sz_strings_join_best
 */
template <a_host_accessible_allocator allocator_type_ = std::allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<string<allocator_type_>> strings_join(strings_view_t strings, string_view_t between,
                                               allocator_type_ allocator = {},
                                               stream<vendor_> const &stream = {}) noexcept {
    sz_string_view_t const frames[2] {};
    return strings_join(std::span<sz_strings_view_t const>(&strings.raw, 1), frames, between, allocator, stream);
}

/** Fills @p column through @p split: one pass on a tape of no parts counts them, and a second fills
 *  a tape of that many parts over the @p bound bytes a split of the text never exceeds. */
template <typename allocator_type_, typename split_type_, sz_capability_t vendor_>
status_t split_tape_(strings<allocator_type_> &column, std::size_t bound, stream<vendor_> const &stream,
                     split_type_ &&split) noexcept {
    sz_u64_t first = 0;
    sz_strings_span_t measuring {};
    measuring.layout = sz_strings_u64_tape_k, measuring.data.u64_tape.offsets = &first;
    sz_size_t count = 0;
    status_t const measured = static_cast<status_t>(split(measuring, &count));
    if (failed(measured)) return measured;
    std::size_t malformed_index = 0;
    return write_tape_(
        column, count, bound, sz_workspace_t {}, malformed_index, stream,
        [&](sz_strings_span_t const &tape, sz_size_t *, void *, sz_size_t) { return split(tape, &count); });
}

/**
 *  @brief Splits @p text at the bytes of @p delimiters into the caller's @p tape, like
 *      <tt>bytes.split</tt>.
 *  @param[in] text The text to split.
 *  @param[in] delimiters The bytes to split at.
 *  @param[in] kind Whether every delimiter or only a run of them ends a part.
 *  @param[in,out] tape Blocks for the parts, in the offsets width it names.
 *  @param[out] count The parts the whole text splits into, whether or not the tape holds them;
 *      its offsets, as @c strings_to_tape writes them, name the bytes those it holds need.
 *  @param[in] stream The calling CPU thread, as only CPUs split.
 *  @sa sz_strings_split_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_split(string_view_t text, byteset_t const &delimiters, sz_split_kind_t kind,
                       sz_strings_span_t const &tape, std::size_t &count, stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_strings_split_best(text.data(), text.size(), &delimiters.raw(), kind, &tape, &count,
                                                       stream.capabilities(), stream.get()));
}

/**
 *  @brief Splits @p text at the bytes of @p delimiters into an owned column, like
 *      <tt>bytes.split</tt>, while the lazy @c sz::split walks a string without allocating.
 *  @param[in] text The text to split.
 *  @param[in] delimiters The bytes to split at.
 *  @param[in] kind Whether every delimiter or only a run of them ends a part.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread, as only CPUs split.
 *  @sa sz_strings_split_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_split(string_view_t text, byteset_t const &delimiters, sz_split_kind_t kind,
                                                 allocator_type_ allocator = {},
                                                 stream<vendor_> const &stream = {}) noexcept {
    strings<allocator_type_> column(allocator);
    status_t const status = split_tape_(
        column, text.size(), stream, [&](sz_strings_span_t const &tape, sz_size_t *count) {
            return sz_strings_split_best(text.data(), text.size(), &delimiters.raw(), kind, &tape, count,
                                         stream.capabilities(), stream.get());
        });
    return {std::move(column), status};
}

/**
 *  @brief Splits @p text into the caller's @p tape of lines without their breaks, like
 *      <tt>str.splitlines</tt>.
 *  @param[in] text The text to split.
 *  @param[in,out] tape Blocks for the lines, in the offsets width it names.
 *  @param[out] count The lines the whole text splits into, whether or not the tape holds them.
 *  @param[in] stream The calling CPU thread, as only CPUs split.
 *  @sa sz_strings_split_lines_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_split_lines(string_view_t text, sz_strings_span_t const &tape, std::size_t &count,
                             stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(
        sz_strings_split_lines_best(text.data(), text.size(), &tape, &count, stream.capabilities(), stream.get()));
}

/**
 *  @brief Splits @p text into an owned column of lines without their breaks, like
 *      <tt>str.splitlines</tt>.
 *  @param[in] text The text to split.
 *  @param[in] allocator Serves the returned column.
 *  @param[in] stream The calling CPU thread, as only CPUs split.
 *  @sa sz_strings_split_lines_best
 */
template <a_host_accessible_allocator allocator_type_ = heap_allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<strings<allocator_type_>> strings_split_lines(string_view_t text, allocator_type_ allocator = {},
                                                       stream<vendor_> const &stream = {}) noexcept {
    strings<allocator_type_> column(allocator);
    status_t const status = split_tape_(column, text.size(), stream,
                                        [&](sz_strings_span_t const &tape, sz_size_t *count) {
                                            return sz_strings_split_lines_best(text.data(), text.size(), &tape, count,
                                                                               stream.capabilities(), stream.get());
                                        });
    return {std::move(column), status};
}

/**
 *  @brief Maps all characters in the @p source string into the @p target buffer using the provided
 *      lookup @p table.
 *  @param[in] source The characters to map.
 *  @param[in] table The byte-to-byte mapping.
 *  @param[out] target Where the mapped characters go, @p source's own bytes for an in-place map.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @sa sz_strings_lookup_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_lookup(string_view_t source, look_up_table_t const &table, char *target,
                        stream<vendor_> const &stream = {}) noexcept {
    // A one-string tape over the caller's buffers, in the offsets width the kernel writes, so it
    // allocates nothing; in place it shares the offsets, making it the very tape the kernel reads.
    sz_size_t const length = source.size();
    sz_u32_t narrow_source[2] = {0, (sz_u32_t)length}, narrow_target[2] = {0, (sz_u32_t)length};
    sz_u64_t wide_source[2] = {0, length}, wide_target[2] = {0, length};
    bool const in_place = source.data() == target;
    sz_strings_view_t strings;
    sz_strings_span_t tape;
    strings.count = tape.count = 1, tape.payload_bytes = length;
    if (length < 0xFFFFFFFFu) {
        strings.layout = tape.layout = sz_strings_u32_tape_k;
        strings.data.u32_tape.data = source.data(), strings.data.u32_tape.offsets = narrow_source;
        tape.data.u32_tape.data = target, tape.data.u32_tape.offsets = in_place ? narrow_source : narrow_target;
    }
    else {
        strings.layout = tape.layout = sz_strings_u64_tape_k;
        strings.data.u64_tape.data = source.data(), strings.data.u64_tape.offsets = wide_source;
        tape.data.u64_tape.data = target, tape.data.u64_tape.offsets = in_place ? wide_source : wide_target;
    }
    return static_cast<status_t>(sz_strings_lookup_best(&strings, nullptr, 1, (sz_cptr_t)table.raw(), &tape, nullptr, 0,
                                                        stream.capabilities(), stream.get()));
}

/**
 *  @brief Replaces @b (in-place) all characters in the string using the provided lookup table.
 *  @sa sz_strings_lookup_best
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t strings_lookup(string_span_t string, look_up_table_t const &table,
                        stream<vendor_> const &stream = {}) noexcept {
    return strings_lookup(string_view_t(string.data(), string.size()), table, string.data(), stream);
}

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_STRINGS_VERBS_HPP_
