/**
 *  @file cpp/stringzilla/substrings.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief Multi-pattern substring search: one compiled Aho-Corasick engine over many haystacks.
 */
#ifndef STRINGZILLA_SUBSTRINGS_HPP_
#define STRINGZILLA_SUBSTRINGS_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include "stringzilla/substrings.h" // `sz_substrings_engine_init`, `sz_substrings_counts`

#include "stringzilla/strings.hpp" // `strings_view_t`

#include "stringzilla/devices.hpp" // `stream`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief A vocabulary of needles compiled once, then streamed over any number of haystack batches.
 *
 *  No verb writes the engine, so any number of threads or streams may run rounds at once, each in
 *  its own workspace of @ref workspace.
 *
 *  @tparam vendor_ Whose streams it takes, @c sz_cap_cuda_k for one.
 *  @sa sz_substrings_engine_init, sz_substrings_workspace, sz_substrings_contains,
 *      sz_substrings_counts, sz_substrings_search, sz_substrings_replace, sz_substrings_bm25_scores
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
class substrings_engine {
    sz_substrings_engine_t raw_ {};

  public:
    /** Holds nothing, so every verb refuses. */
    substrings_engine() noexcept = default;
    substrings_engine(substrings_engine &&other) noexcept : raw_(std::exchange(other.raw_, {})) {}
    substrings_engine &operator=(substrings_engine &&other) noexcept {
        if (this == &other) return *this;
        sz_substrings_engine_free(&raw_, nullptr);
        raw_ = std::exchange(other.raw_, {});
        return *this;
    }
    ~substrings_engine() noexcept { sz_substrings_engine_free(&raw_, nullptr); }

    /**
     *  @brief Compiles @p needles for the best capability of @p stream.
     *  @param[in] needles The vocabulary, none of it empty.
     *  @param[in] case_sensitivity Whether both sides are folded before they meet, or kept as is.
     *  @param[in] overlap_policy The cover every round runs.
     *  @param[in] hot_states States kept in the dense hot rows, or
     *      @ref STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO to fill a fixed byte budget.
     *  @param[in] matches_budget Matches one device round may emit, zero asking for a default.
     *  @param[in] haystacks_budget Haystacks one device round may carry, zero asking for a default.
     *  @param[in] allocator Source of the engine's block, kept until it is destroyed, or null for
     *      the heap on the CPU, CUDA and ROCm, whose kernels read a copy queued into the stream's
     *      device memory, and shared Metal storage on Metal.
     *  @param[in] stream The calling CPU thread by default, or a device to run on.
     */
    static expected<substrings_engine> make(strings_view_t needles, sz_case_sensitivity_t case_sensitivity,
                                            sz_substrings_overlap_policy_t overlap_policy, std::size_t hot_states,
                                            std::size_t matches_budget, std::size_t haystacks_budget,
                                            sz_allocator_t *allocator = nullptr,
                                            stream<vendor_> const &stream = {}) noexcept {
        expected<substrings_engine> made {{}, status_t::success_k};
        made.status = static_cast<status_t>(sz_substrings_engine_init(
            &made.value.raw_, &needles.raw, case_sensitivity, overlap_policy, hot_states, matches_budget,
            haystacks_budget, allocator, stream.capabilities(), stream.get()));
        return made;
    }

    /** Needles the vocabulary holds, which bounds every reported @c needle_index. */
    std::size_t needles_count() const noexcept { return raw_.needles_count; }

    /** The cover every round runs, fixed when the engine was compiled. */
    sz_substrings_overlap_policy_t overlap_policy() const noexcept { return raw_.overlap_policy; }

    /** The C engine, for a caller that runs one kernel of its own choice over it. */
    sz_substrings_engine_t const &raw() const noexcept sz_lifetime_bound_ { return raw_; }

    /** The workspace every verb takes for up to @p haystacks_count haystacks of
     *  @p haystacks_bytes bytes together, from those sizes alone, never joining @p stream. */
    expected<sz_workspace_t> workspace(std::size_t haystacks_count, std::size_t haystacks_bytes,
                                       stream<vendor_> const &stream = {}) const noexcept {
        expected<sz_workspace_t> sized {{}, status_t::success_k};
        sized.status = static_cast<status_t>(
            sz_substrings_workspace(&raw_, haystacks_count, haystacks_bytes, &sized.value, stream.get()));
        return sized;
    }

    /**
     *  @brief Marks which haystacks hold any match, one bit each, the lowest bit first.
     *  @param[in] haystacks The texts to search.
     *  @param[out] contained At least one bit per haystack.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref workspace for these
     *      haystacks, reachable by the engine's device, which no other call touches until this
     *      one is done.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, or a @p contained bitmap holding
     *    fewer bits than there are haystacks.
     */
    status_t contains(strings_view_t haystacks, std::span<sz_u1x8_t> contained, std::span<byte_t> workspace,
                      stream<vendor_> const &stream = {}) const noexcept {
        if (contained.size() < haystacks.size() / 8 + (haystacks.size() % 8 != 0))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_substrings_contains(&raw_, &haystacks.raw, contained.data(), workspace.data(),
                                                            workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Counts every haystack's matches, haystack @c h at @c h * @p counts_stride bytes in.
     *  @param[in] haystacks The texts to search.
     *  @param[out] counts The per-haystack counts, undefined when @p overflow is not zero.
     *  @param[in] counts_stride Bytes from one haystack's count to the next.
     *  @param[out] overflow Matches past the engine's budget before any cover, zero when all fit,
     *      device-reachable on a device and written in stream order.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref workspace for these
     *      haystacks, reachable by the engine's device, which no other call touches until this
     *      one is done.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, a @p counts span shorter than the whole
     *    strided column, or a stride that is zero or not a whole number of entries.
     */
    status_t counts(strings_view_t haystacks, std::span<std::size_t> counts, std::size_t counts_stride,
                    std::size_t &overflow, std::span<byte_t> workspace,
                    stream<vendor_> const &stream = {}) const noexcept {
        if (counts.size_bytes() < strided_bytes_(haystacks.size(), counts_stride, sizeof(std::size_t)))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_substrings_counts(&raw_, &haystacks.raw, counts.data(), counts_stride,
                                                          &overflow, workspace.data(), workspace.size_bytes(),
                                                          stream.get()));
    }

    /**
     *  @brief Reports every match, ascending by haystack, as many as @p matches holds.
     *  @param[in] haystacks The texts to search.
     *  @param[out] matches Room for the matches; an empty span sizes only.
     *  @param[out] matches_offsets One boundary per haystack plus one, the last the total after the
     *      cover, whether or not the matches fit; undefined when @p overflow is not zero.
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
        return static_cast<status_t>(sz_substrings_search(&raw_, &haystacks.raw, matches.data(), matches.size(),
                                                          matches_offsets.data(), &overflow, workspace.data(),
                                                          workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Rewrites every haystack with one replacement per needle, into one @p target.
     *  @param[in] haystacks The texts to rewrite.
     *  @param[in] replacements One replacement per needle; an empty one deletes.
     *  @param[out] target Room for the rewrite, receiving as many of its leading bytes as fit;
     *      an empty span sizes only.
     *  @param[out] offsets One rewritten boundary per haystack plus one, the last the total,
     *      whether or not @p target held it; undefined when @p overflow is not zero.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, @p offsets holding no more boundaries
     *    than haystacks, or @p replacements lacking one entry per needle.
     *  - @c unknown_k The engine keeps overlapping matches, which leave no cover to rewrite.
     */
    status_t replace(strings_view_t haystacks, strings_view_t replacements, std::span<char> target,
                     std::span<std::size_t> offsets, std::size_t &overflow, std::span<byte_t> workspace,
                     stream<vendor_> const &stream = {}) const noexcept {
        if (offsets.size() <= haystacks.size()) return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_substrings_replace(&raw_, &haystacks.raw, &replacements.raw, target.data(),
                                                           target.size(), offsets.data(), &overflow, workspace.data(),
                                                           workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Scores every haystack against the vocabulary as one BM25 query, haystack @c h at
     *      @c h * @p scores_stride bytes into @p scores.
     *  @param[in] haystacks The documents to score.
     *  @param[in] document_lengths One length per haystack to normalize by, or empty for each
     *      haystack's byte length.
     *  @param[in] parameters BM25's continuous parameters.
     *  @param[in] needle_weights One weight per needle.
     *  @param[out] scores The per-haystack scores.
     *  @param[in] scores_stride Bytes from one haystack's score to the next.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A short @p workspace, a non-empty @p document_lengths,
     *    @p needle_weights or @p scores shorter than its axis, or a length normalization without a
     *    positive average length.
     */
    status_t bm25_scores(strings_view_t haystacks, std::span<float const> document_lengths,
                         sz_substrings_bm25_t const &parameters, std::span<float const> needle_weights,
                         std::span<float> scores, std::size_t scores_stride, std::span<byte_t> workspace,
                         stream<vendor_> const &stream = {}) const noexcept {
        if (!document_lengths.empty() && document_lengths.size() < haystacks.size())
            return status_t::unexpected_dimensions_k;
        if (needle_weights.size() < raw_.needles_count) return status_t::unexpected_dimensions_k;
        if (scores.size_bytes() < strided_bytes_(haystacks.size(), scores_stride, sizeof(float)))
            return status_t::unexpected_dimensions_k;
        float const *lengths = document_lengths.empty() ? nullptr : document_lengths.data();
        return static_cast<status_t>(sz_substrings_bm25_scores(&raw_, &haystacks.raw, lengths, &parameters,
                                                               needle_weights.data(), scores.data(), scores_stride,
                                                               workspace.data(), workspace.size_bytes(), stream.get()));
    }
};

using substrings_engine_t = substrings_engine<>;

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_SUBSTRINGS_HPP_
