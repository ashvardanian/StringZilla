/**
 *  @file cpp/stringzilla/levenshtein.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief Levenshtein edit distances from a prepared batch of queries to batches of candidates.
 */
#ifndef STRINGZILLA_LEVENSHTEIN_HPP_
#define STRINGZILLA_LEVENSHTEIN_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include "stringzilla/levenshtein.h" // `sz_levenshtein_engine_init`, `sz_levenshtein_distances`

#include "stringzilla/strings.hpp" // `strings_view_t`

#include "stringzilla/devices.hpp" // `default_capabilities`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief A prepared batch of queries, scored against any number of candidate batches.
 *  @sa sz_levenshtein_engine_init, sz_levenshtein_distances
 */
class levenshtein_engine_t {
    sz_levenshtein_engine_t raw_ {};

  public:
    /** Holds nothing, so every verb refuses. */
    levenshtein_engine_t() noexcept = default;
    levenshtein_engine_t(levenshtein_engine_t &&other) noexcept : raw_(std::exchange(other.raw_, {})) {}
    levenshtein_engine_t &operator=(levenshtein_engine_t &&other) noexcept {
        std::swap(raw_, other.raw_);
        return *this;
    }
    ~levenshtein_engine_t() noexcept { sz_levenshtein_engine_free(&raw_, nullptr); }

    /**
     *  @brief Prepares @p queries for the best capability of @p capabilities.
     *  @param[in] queries The patterns every candidate is scored against.
     *  @param[in] symbol Whether a distance counts bytes or UTF-8 runes.
     *  @param[in] allocator Source of the engine's block, kept until it is destroyed, or null for
     *      the heap on the CPU, CUDA and ROCm, whose kernels read a copy queued into the stream's
     *      device memory, and shared Metal storage on Metal.
     *  @param[in] capabilities Capabilities to pick from.
     *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
     */
    static expected<levenshtein_engine_t> make(strings_view_t queries, sz_levenshtein_symbol_t symbol,
                                               sz_allocator_t *allocator = nullptr,
                                               sz_capability_t capabilities = default_capabilities(),
                                               sz_stream_t stream = nullptr) noexcept {
        expected<levenshtein_engine_t> made {{}, status_t::success_k};
        made.status = static_cast<status_t>(
            sz_levenshtein_engine_init(&made.value.raw_, &queries.raw, symbol, capabilities, allocator, stream));
        return made;
    }

    /** Queries the batch holds, which is the first axis of every output. */
    std::size_t queries_count() const noexcept { return raw_.count; }

    /** The alphabet the batch was prepared over. */
    sz_levenshtein_symbol_t symbol() const noexcept { return raw_.symbol; }

    /** The C engine, for a caller that runs one kernel of its own choice over it. */
    sz_levenshtein_engine_t const &raw() const noexcept { return raw_; }

    /** The workspace @ref distances takes for up to @p candidates_count candidates of
     *  @p candidates_bytes bytes together, from those sizes alone, never joining @p stream. */
    expected<sz_workspace_t> distances_workspace(std::size_t candidates_count, std::size_t candidates_bytes,
                                                 sz_stream_t stream = nullptr) const noexcept {
        expected<sz_workspace_t> sized {{}, status_t::success_k};
        sized.status = static_cast<status_t>(
            sz_levenshtein_distances_workspace(&raw_, candidates_count, candidates_bytes, &sized.value, stream));
        return sized;
    }

    /**
     *  @brief Distances into a @b [queries, candidates] block, rows a stride apart.
     *  @param[in] candidates The texts every query is scored against.
     *  @param[in] symbol_counts Empty, or each candidate's exact length in the engine's symbols,
     *      which a host sweep reads instead of counting; a device reads none.
     *  @param[in] order Empty, or a permutation of the candidate indices to visit them in,
     *      grouping similar lengths so a host sweep runs shorter; a device reads none.
     *  @param[in] bound The largest distance reported exactly; a candidate past it reports
     *      @p bound + 1. @c SIZE_MAX keeps every distance exact.
     *  @param[out] distances The block, device-reachable on a device.
     *  @param[in] distances_stride Bytes from one query's row to the next.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref distances_workspace
     *      for these candidates, device-reachable on a device, untouched by other calls until
     *      this one ends.
     *  @param[in] stream Null on the CPU, or the stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A stride under one row, @p distances shorter than the block,
     *    hints not one per candidate, an @p order index past them, or a short @p workspace.
     */
    status_t distances(strings_view_t candidates, std::span<std::size_t const> symbol_counts,
                       std::span<std::size_t const> order, std::size_t bound, std::span<std::size_t> distances,
                       std::size_t distances_stride, std::span<byte_t> workspace,
                       sz_stream_t stream = nullptr) const noexcept {
        std::size_t const count = candidates.size();
        std::size_t const row_bytes = strided_bytes_(count, sizeof(std::size_t), sizeof(std::size_t));
        if (distances_stride < row_bytes) return status_t::unexpected_dimensions_k;
        if (distances.size_bytes() < strided_bytes_(raw_.count, distances_stride, row_bytes))
            return status_t::unexpected_dimensions_k;
        if ((!symbol_counts.empty() && symbol_counts.size() != count) || (!order.empty() && order.size() != count))
            return status_t::unexpected_dimensions_k;
        for (std::size_t const index : order)
            if (index >= count) return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(
            sz_levenshtein_distances(&raw_, &candidates.raw, symbol_counts.empty() ? nullptr : symbol_counts.data(),
                                     order.empty() ? nullptr : order.data(), bound, distances.data(), distances_stride,
                                     workspace.data(), workspace.size_bytes(), stream));
    }
};

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_LEVENSHTEIN_HPP_
