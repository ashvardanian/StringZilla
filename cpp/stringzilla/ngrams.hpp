/**
 *  @file cpp/stringzilla/ngrams.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief N-gram overlaps of prepared queries with batches of candidates, and MinHash sketches.
 */
#ifndef STRINGZILLA_NGRAMS_HPP_
#define STRINGZILLA_NGRAMS_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include <cstdint> // `std::uint8_t`

#include "stringzilla/ngrams.h" // `sz_ngrams_engine_init`, `sz_ngrams_overlaps`, `sz_ngrams_sketches`

#include "stringzilla/strings.hpp" // `strings_view_t`

#include "stringzilla/devices.hpp" // `stream`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief Queries filed at one or more N-gram widths, overlapped with any number of candidate
 *      batches, and sketching any batch of texts at those widths.
 *
 *  The engine is never written once made, so any number of threads and streams share it, each verb
 *  running in a workspace of its own of the bytes its sizing query reports.
 *
 *  @tparam vendor_ Whose streams it takes, @c sz_cap_cuda_k for one.
 *  @sa sz_ngrams_engine_init, sz_ngrams_overlaps_workspace, sz_ngrams_overlaps,
 *      sz_ngrams_sketches_workspace, sz_ngrams_sketches
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
class ngrams_engine {
    sz_ngrams_engine_t raw_ {};

  public:
    /** Holds nothing, so every verb refuses. */
    ngrams_engine() noexcept = default;
    ngrams_engine(ngrams_engine &&other) noexcept : raw_(std::exchange(other.raw_, {})) {}
    ngrams_engine &operator=(ngrams_engine &&other) noexcept {
        if (this == &other) return *this;
        sz_ngrams_engine_free(&raw_, nullptr);
        raw_ = std::exchange(other.raw_, {});
        return *this;
    }
    ~ngrams_engine() noexcept { sz_ngrams_engine_free(&raw_, nullptr); }

    /**
     *  @brief Files @p queries at every width in @p window_widths with the best of @p stream.
     *  @param[in] queries The texts whose N-grams are filed, or none to only sketch.
     *  @param[in] window_widths Window widths in bytes, each at least one, the last axis of
     *      every overlap output.
     *  @param[in] candidates_budget Candidates one round may carry where a backend keeps state per
     *      candidate, zero asking for its default.
     *  @param[in] allocator Source of the engine's blocks, kept until it is destroyed, or null for
     *      the heap on the CPU, CUDA and ROCm, whose kernels read a copy queued into the stream's
     *      device memory, and shared Metal storage on Metal.
     *  @param[in] stream The calling CPU thread by default, or a device to run on.
     */
    static expected<ngrams_engine> make(strings_view_t queries, std::span<std::size_t const> window_widths,
                                        std::size_t candidates_budget, sz_allocator_t *allocator = nullptr,
                                        stream<vendor_> const &stream = {}) noexcept {
        expected<ngrams_engine> made {{}, status_t::success_k};
        made.status = static_cast<status_t>(sz_ngrams_engine_init(&made.value.raw_, &queries.raw, window_widths.data(),
                                                                  window_widths.size(), candidates_budget, allocator,
                                                                  stream.capabilities(), stream.get()));
        return made;
    }

    /** Queries filed, the first axis of every overlap output, or zero to only sketch. */
    std::size_t queries_count() const noexcept { return raw_.count; }

    /** Window widths, the last axis of every overlap output. */
    std::size_t widths_count() const noexcept { return raw_.widths_count; }

    /** The C engine, for a caller that runs one kernel of its own choice over it. */
    sz_ngrams_engine_t const &raw() const noexcept sz_lifetime_bound_ { return raw_; }

    /** The workspace @ref overlaps takes for up to @p candidates_count candidates of
     *  @p candidates_bytes bytes together, from those sizes alone. */
    expected<sz_workspace_t> overlaps_workspace(std::size_t candidates_count, std::size_t candidates_bytes,
                                                stream<vendor_> const &stream = {}) const noexcept {
        expected<sz_workspace_t> sized {{}, status_t::success_k};
        sized.status = static_cast<status_t>(
            sz_ngrams_overlaps_workspace(&raw_, candidates_count, candidates_bytes, &sized.value, stream.get()));
        return sized;
    }

    /** The workspace @ref sketches takes for up to @p texts_count texts of @p texts_bytes
     *  bytes together, at @p slots slots a sketch. */
    expected<sz_workspace_t> sketches_workspace(std::size_t texts_count, std::size_t texts_bytes, std::size_t slots,
                                                stream<vendor_> const &stream = {}) const noexcept {
        expected<sz_workspace_t> sized {{}, status_t::success_k};
        sized.status = static_cast<status_t>(
            sz_ngrams_sketches_workspace(&raw_, texts_count, texts_bytes, slots, &sized.value, stream.get()));
        return sized;
    }

    /**
     *  @brief Shares of every query's distinct N-grams each candidate holds, per width, into a
     *      @b [queries, candidates, widths] block with a unit-strided width axis.
     *  @param[in] candidates The texts probed against the queries.
     *  @param[in] radius The share of a query's distinct N-grams a pair may miss and stay exact.
     *  @param[out] shares The block, device-reachable on a device.
     *  @param[in] shares_query_stride Bytes from one query's plane to the next.
     *  @param[in] shares_candidate_stride Bytes from one candidate's row to the next.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref overlaps_workspace for
     *      these candidates, aligned to @c sz_default_alignment_k, device-reachable on a device.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p shares is shorter than the block, or a short @p workspace.
     */
    status_t overlaps(strings_view_t candidates, float radius, std::span<float> shares, std::size_t shares_query_stride,
                      std::size_t shares_candidate_stride, std::span<byte_t> workspace,
                      stream<vendor_> const &stream = {}) const noexcept {
        std::size_t const row_bytes = strided_bytes_(raw_.widths_count, sizeof(float), sizeof(float));
        std::size_t const plane_bytes = strided_bytes_(candidates.size(), shares_candidate_stride, row_bytes);
        if (shares.size_bytes() < strided_bytes_(raw_.count, shares_query_stride, plane_bytes))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_ngrams_overlaps(&raw_, &candidates.raw, radius, shares.data(),
                                                        shares_query_stride, shares_candidate_stride, workspace.data(),
                                                        workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief One MinHash sketch of @p slots bytes per text of @p texts, at the engine's widths.
     *  @param[in] texts The texts to sketch.
     *  @param[in] slots Bytes of one sketch.
     *  @param[out] sketches The sketches, device-reachable on a device.
     *  @param[in] sketches_stride Bytes from one sketch to the next.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref sketches_workspace,
     *      aligned to @c sz_default_alignment_k and device-reachable on a device.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p sketches or @p workspace is shorter than this call needs.
     */
    status_t sketches(strings_view_t texts, std::size_t slots, std::span<std::uint8_t> sketches,
                      std::size_t sketches_stride, std::span<byte_t> workspace,
                      stream<vendor_> const &stream = {}) const noexcept {
        if (sketches.size_bytes() < strided_bytes_(texts.size(), sketches_stride, slots))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_ngrams_sketches(&raw_, &texts.raw, slots, sketches.data(), sketches_stride,
                                                        workspace.data(), workspace.size_bytes(), stream.get()));
    }
};

using ngrams_engine_t = ngrams_engine<>;

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_NGRAMS_HPP_
