/**
 *  @file cpp/stringzilla/regex.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief Multi-pattern regular expressions: one compiled engine over many haystacks.
 */
#ifndef STRINGZILLA_REGEX_HPP_
#define STRINGZILLA_REGEX_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include "stringzilla/regex.h" // `sz_regex_engine_init`, `sz_regex_counts`

#include "stringzilla/strings.hpp" // `strings_view_t`

#include "stringzilla/devices.hpp" // `stream`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief A vocabulary of patterns compiled once, then matched over any number of haystack batches.
 *
 *  No verb writes the engine, so any number of threads or streams may run calls at once, each in
 *  its own workspace of @ref workspace.
 *
 *  @tparam vendor_ Whose streams it takes, @c sz_cap_cuda_k for one.
 *  @sa sz_regex_engine_init, sz_regex_workspace, sz_regex_contains, sz_regex_counts,
 *      sz_regex_search, sz_regex_replace, sz_regex_extract
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
class regex_engine {
    sz_regex_engine_t raw_ {};

  public:
    /** Holds nothing, so every verb refuses. */
    regex_engine() noexcept = default;
    regex_engine(regex_engine &&other) noexcept : raw_(std::exchange(other.raw_, {})) {}
    regex_engine &operator=(regex_engine &&other) noexcept {
        if (this == &other) return *this;
        sz_regex_engine_free(&raw_, nullptr);
        raw_ = std::exchange(other.raw_, {});
        return *this;
    }
    ~regex_engine() noexcept { sz_regex_engine_free(&raw_, nullptr); }

    /**
     *  @brief Compiles @p patterns for the best capability of @p stream.
     *  @param[in] patterns The vocabulary; the lower index wins a tie at one position.
     *  @param[in] case_sensitivity Whether patterns match bytes as written, or fold both sides.
     *  @param[out] malformed_index The first refused pattern, written on @c invalid_syntax_k.
     *  @param[in] matches_budget Candidate starts each device segment may mark, zero for default.
     *  @param[in] allocator Source of the engine's block, kept until it is destroyed, or null for
     *      the heap on the CPU, CUDA and ROCm, whose kernels read a copy queued into the stream's
     *      device memory, and shared Metal storage on Metal.
     *  @param[in] stream The calling CPU thread by default, or a device to run on.
     */
    static expected<regex_engine> make(strings_view_t patterns, sz_case_sensitivity_t case_sensitivity,
                                       std::size_t &malformed_index, std::size_t matches_budget = 0,
                                       sz_allocator_t *allocator = nullptr,
                                       stream<vendor_> const &stream = {}) noexcept {
        expected<regex_engine> made {{}, status_t::success_k};
        made.status = static_cast<status_t>(sz_regex_engine_init(&made.value.raw_, &patterns.raw, case_sensitivity,
                                                                 matches_budget, &malformed_index, allocator,
                                                                 stream.capabilities(), stream.get()));
        return made;
    }

    /** Patterns the vocabulary holds, which bounds every reported @c needle_index. */
    std::size_t patterns_count() const noexcept { return raw_.patterns_count; }

    /** The C engine, for a caller that runs one kernel of its own choice over it. */
    sz_regex_engine_t const &raw() const noexcept sz_lifetime_bound_ { return raw_; }

    /** The workspace every verb takes for up to @p haystacks_count haystacks of
     *  @p haystacks_bytes bytes together, from those sizes alone, never joining @p stream. */
    expected<sz_workspace_t> workspace(std::size_t haystacks_count, std::size_t haystacks_bytes,
                                       stream<vendor_> const &stream = {}) const noexcept {
        expected<sz_workspace_t> sized {{}, status_t::success_k};
        sized.status = static_cast<status_t>(
            sz_regex_workspace(&raw_, haystacks_count, haystacks_bytes, &sized.value, stream.get()));
        return sized;
    }

    /**
     *  @brief Marks which haystacks hold any match, one bit each, the lowest bit first.
     *  @param[in] haystacks The texts to search.
     *  @param[out] contained At least one bit per haystack.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, or too few bits in @p contained.
     */
    status_t contains(strings_view_t haystacks, std::span<sz_u1x8_t> contained, std::size_t &overflow,
                      std::span<byte_t> workspace, stream<vendor_> const &stream = {}) const noexcept {
        if (contained.size() < haystacks.size() / 8 + (haystacks.size() % 8 != 0))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_regex_contains(&raw_, &haystacks.raw, contained.data(), &overflow,
                                                       workspace.data(), workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Counts every haystack's leftmost-first matches, haystack @c h starting
     *      @c h * @p counts_stride bytes into @p counts.
     *  @param[in] haystacks The texts to search.
     *  @param[out] counts The per-haystack counts.
     *  @param[in] counts_stride Bytes from one haystack's count to the next.
     *  @param[out] overflow Zero when the call ran whole; else the outputs are undefined.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref workspace for these
     *      haystacks, reachable by the engine's device, which no other call touches until this
     *      one is done.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, @p counts shorter than the strided
     *    column, or a stride of zero or not a whole number of entries.
     */
    status_t counts(strings_view_t haystacks, std::span<std::size_t> counts, std::size_t counts_stride,
                    std::size_t &overflow, std::span<byte_t> workspace,
                    stream<vendor_> const &stream = {}) const noexcept {
        if (counts.size_bytes() < strided_bytes_(haystacks.size(), counts_stride, sizeof(std::size_t)))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_regex_counts(&raw_, &haystacks.raw, counts.data(), counts_stride, &overflow,
                                                     workspace.data(), workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Reports every leftmost-first match, ascending by haystack, then by start, as many as
     *      @p matches holds.
     *  @param[in] haystacks The texts to search.
     *  @param[out] matches Room for the matches; an empty span sizes only.
     *  @param[out] matches_offsets One boundary per haystack plus one, the last the total, filled
     *      whether or not the matches fit.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, or @p matches_offsets holding no more
     *    boundaries than haystacks.
     */
    status_t search(strings_view_t haystacks, std::span<sz_match_t> matches, std::span<std::size_t> matches_offsets,
                    std::size_t &overflow, std::span<byte_t> workspace,
                    stream<vendor_> const &stream = {}) const noexcept {
        if (matches_offsets.size() <= haystacks.size()) return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_regex_search(&raw_, &haystacks.raw, matches.data(), matches.size(),
                                                     matches_offsets.data(), &overflow, workspace.data(),
                                                     workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Rewrites every haystack, each match by its pattern's replacement, into one @p target.
     *  @param[in] haystacks The texts to rewrite.
     *  @param[in] replacements One replacement per pattern, naming groups as <tt>$N</tt>.
     *  @param[out] target Room for the rewrite; an empty span sizes only.
     *  @param[out] offsets One rewritten boundary per haystack plus one, the last the total, filled
     *      whether or not @p target held the rewrite.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, @p offsets holding no more boundaries
     *    than haystacks, or @p replacements lacking one entry per pattern.
     */
    status_t replace(strings_view_t haystacks, strings_view_t replacements, std::span<char> target,
                     std::span<std::size_t> offsets, std::size_t &overflow, std::span<byte_t> workspace,
                     stream<vendor_> const &stream = {}) const noexcept {
        if (offsets.size() <= haystacks.size()) return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_regex_replace(&raw_, &haystacks.raw, &replacements.raw, target.data(),
                                                      target.size(), offsets.data(), &overflow, workspace.data(),
                                                      workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Locates the groups of each haystack's first match of @p pattern_index, a row for the
     *      whole match and one per group that took part, as many as @p groups holds.
     *  @param[in] haystacks The texts to search.
     *  @param[in] pattern_index The pattern whose groups to locate.
     *  @param[out] groups Room for the rows; an empty span sizes only.
     *  @param[out] groups_offsets One boundary per haystack plus one, the last the total, filled
     *      whether or not the rows fit.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, @p groups_offsets holding no more
     *    boundaries than haystacks, or @p pattern_index past the vocabulary.
     */
    status_t extract(strings_view_t haystacks, std::size_t pattern_index, std::span<sz_match_t> groups,
                     std::span<std::size_t> groups_offsets, std::size_t &overflow, std::span<byte_t> workspace,
                     stream<vendor_> const &stream = {}) const noexcept {
        if (groups_offsets.size() <= haystacks.size()) return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_regex_extract(&raw_, &haystacks.raw, pattern_index, groups.data(),
                                                      groups.size(), groups_offsets.data(), &overflow, workspace.data(),
                                                      workspace.size_bytes(), stream.get()));
    }
};

using regex_engine_t = regex_engine<>;

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_REGEX_HPP_
