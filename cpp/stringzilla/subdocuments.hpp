/**
 *  @file cpp/stringzilla/subdocuments.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief JSON and XML path queries: one compiled engine over many documents.
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_HPP_
#define STRINGZILLA_SUBDOCUMENTS_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_init`, `sz_subdocuments_counts`

#include "stringzilla/strings.hpp" // `strings_view_t`

#include "stringzilla/devices.hpp" // `stream`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief A vocabulary of JSON or XML paths compiled once, then walked over document batches.
 *
 *  The engine is never written once made, so any number of threads and streams share it, each
 *  call running in a workspace of its own, sized by @ref workspace.
 *
 *  @tparam vendor_ Whose streams it takes, @c sz_cap_cuda_k for one.
 *  @sa sz_subdocuments_engine_init, sz_subdocuments_workspace, sz_subdocuments_contains,
 *      sz_subdocuments_counts, sz_subdocuments_search
 */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
class subdocuments_engine {
    sz_subdocuments_engine_t raw_ {};

  public:
    /** Holds nothing, so every verb refuses. */
    subdocuments_engine() noexcept = default;
    subdocuments_engine(subdocuments_engine &&other) noexcept : raw_(std::exchange(other.raw_, {})) {}
    subdocuments_engine &operator=(subdocuments_engine &&other) noexcept {
        if (this == &other) return *this;
        sz_subdocuments_engine_free(&raw_, nullptr);
        raw_ = std::exchange(other.raw_, {});
        return *this;
    }
    ~subdocuments_engine() noexcept { sz_subdocuments_engine_free(&raw_, nullptr); }

    /**
     *  @brief Compiles @p paths for the best capability of @p stream.
     *  @param[in] paths The vocabulary, one RFC 9535 JSON path or XPath 1.0 path per string.
     *  @param[in] format The grammar of the documents every verb reads.
     *  @param[in] options How JSON walks read what RFC 8259 leaves open.
     *  @param[out] malformed_index The first path breaking the grammar or the subset, on failure.
     *  @param[in] allocator Source of the engine's block, kept until it is destroyed, or null for
     *      the heap on the CPU, CUDA and ROCm, whose kernels read a copy queued into the stream's
     *      device memory, and shared Metal storage on Metal.
     *  @param[in] stream The calling CPU thread by default, or a device to run on.
     */
    static expected<subdocuments_engine> make(strings_view_t paths, sz_subdocuments_format_t format,
                                              sz_subdocuments_options_t options, std::size_t &malformed_index,
                                              sz_allocator_t *allocator = nullptr,
                                              stream<vendor_> const &stream = {}) noexcept {
        expected<subdocuments_engine> made {{}, status_t::success_k};
        made.status = static_cast<status_t>(sz_subdocuments_engine_init(&made.value.raw_, &paths.raw, format, options,
                                                                        &malformed_index, allocator,
                                                                        stream.capabilities(), stream.get()));
        return made;
    }

    /** Paths the vocabulary holds, which bounds every reported @c needle_index. */
    std::size_t paths_count() const noexcept { return raw_.paths_count; }

    /** The grammar every document of every verb follows. */
    sz_subdocuments_format_t format() const noexcept { return raw_.format; }

    /** The C engine, for a caller that runs one kernel of its own choice over it. */
    sz_subdocuments_engine_t const &raw() const noexcept sz_lifetime_bound_ { return raw_; }

    /** The workspace every verb takes for up to @p documents_count documents of
     *  @p documents_bytes bytes together, from those sizes alone. */
    expected<sz_workspace_t> workspace(std::size_t documents_count, std::size_t documents_bytes,
                                       stream<vendor_> const &stream = {}) const noexcept {
        expected<sz_workspace_t> sized {{}, status_t::success_k};
        sized.status = static_cast<status_t>(
            sz_subdocuments_workspace(&raw_, documents_count, documents_bytes, &sized.value, stream.get()));
        return sized;
    }

    /**
     *  @brief Marks which documents hold a node some path selects, one bit each, lowest first.
     *  @param[in] documents One document per string.
     *  @param[out] contained At least one bit per document.
     *  @param[out] malformed_index As @ref counts takes it.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p contained holds fewer bits than there are documents, or
     *    @p workspace is short.
     */
    status_t contains(strings_view_t documents, std::span<sz_u1x8_t> contained, std::size_t &malformed_index,
                      std::size_t &overflow, std::span<byte_t> workspace,
                      stream<vendor_> const &stream = {}) const noexcept {
        if (contained.size() < documents.size() / 8 + (documents.size() % 8 != 0))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_subdocuments_contains(&raw_, &documents.raw, contained.data(), &malformed_index,
                                                              &overflow, workspace.data(), workspace.size_bytes(),
                                                              stream.get()));
    }

    /**
     *  @brief Counts every document's selected nodes, once per path, document @c d starting
     *      @c d * @p counts_stride bytes into @p counts.
     *  @param[in] documents One document per string.
     *  @param[out] counts The per-document counts, written in stream order, readable once the
     *      stream is joined.
     *  @param[in] counts_stride Bytes from one document's count to the next.
     *  @param[out] malformed_index The first malformed document, or the documents' count when none
     *      is; on a device, written once the stream is joined.
     *  @param[out] overflow Zero when the call ran whole, else the documents nesting deeper than
     *      the workspace seats, whose outputs are undefined.
     *  @param[in] workspace At least the @c device.smallest_bytes of @ref workspace for these
     *      documents, in memory the engine's device reaches.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c invalid_syntax_k On the CPU, a malformed document.
     *  - @c unexpected_dimensions_k @p counts is shorter than the strided column, the stride is
     *    zero or not a whole number of entries, or a short @p workspace.
     */
    status_t counts(strings_view_t documents, std::span<std::size_t> counts, std::size_t counts_stride,
                    std::size_t &malformed_index, std::size_t &overflow, std::span<byte_t> workspace,
                    stream<vendor_> const &stream = {}) const noexcept {
        if (counts.size_bytes() < strided_bytes_(documents.size(), counts_stride, sizeof(std::size_t)))
            return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_subdocuments_counts(&raw_, &documents.raw, counts.data(), counts_stride,
                                                            &malformed_index, &overflow, workspace.data(),
                                                            workspace.size_bytes(), stream.get()));
    }

    /**
     *  @brief Reports every selected node by document, start and path, as many as @p matches holds.
     *  @param[in] documents One document per string.
     *  @param[out] matches Room for the matches; an empty span sizes only.
     *  @param[out] matches_offsets One boundary per document plus one, the last the total, filled
     *      whether or not the matches fit.
     *  @param[out] malformed_index As @ref counts takes it.
     *  @param[out] overflow As @ref counts takes it.
     *  @param[in] workspace As @ref counts takes it.
     *  @param[in] stream The calling CPU thread by default, or a stream of the engine's device.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p matches_offsets holds no more boundaries than documents, or
     *    @p workspace is short.
     */
    status_t search(strings_view_t documents, std::span<sz_match_t> matches, std::span<std::size_t> matches_offsets,
                    std::size_t &malformed_index, std::size_t &overflow, std::span<byte_t> workspace,
                    stream<vendor_> const &stream = {}) const noexcept {
        if (matches_offsets.size() <= documents.size()) return status_t::unexpected_dimensions_k;
        return static_cast<status_t>(sz_subdocuments_search(&raw_, &documents.raw, matches.data(), matches.size(),
                                                            matches_offsets.data(), &malformed_index, &overflow,
                                                            workspace.data(), workspace.size_bytes(), stream.get()));
    }
};

using subdocuments_engine_t = subdocuments_engine<>;

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_SUBDOCUMENTS_HPP_
