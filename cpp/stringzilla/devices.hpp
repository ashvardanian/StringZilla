/**
 *  @file cpp/stringzilla/devices.hpp
 *  @author Ash Vardanian
 *  @date March 28, 2025
 *  @brief Streams of each vendor, the allocators over them and queued copies, linking the library.
 */
#ifndef STRINGZILLA_DEVICES_HPP_
#define STRINGZILLA_DEVICES_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include <cstddef> // `std::size_t`

#include <exception> // `std::terminate`
#include <utility>   // `std::move`, `std::exchange`

#include "stringzilla/capabilities.h" // `sz_capabilities_enabled_cpu`, `sz_stream_init_cuda`
#include "stringzilla/memory.h"       // `sz_allocator_init_device_cuda`, `sz_memory_copy_best`

#include "stringzilla/memory.hpp" // `stream_allocator_`, `memory_access_t_`
#include "stringzilla/types.hpp"  // `expected`, `status_t`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief The stream of one device with the capabilities to pick kernels from there.
 *  @tparam vendor_ @c sz_cap_cpus_k, @c sz_cap_cuda_k, @c sz_cap_rocm_k or @c sz_cap_metal_k.
 *
 *  A default one runs on the CPU with its best kernels. Device memory allocated on a GPU's stream
 *  must be freed first, while pinned and unified blocks may outlive it.
 */
template <sz_capability_t vendor_>
class stream {
    static_assert(vendor_ == sz_cap_cpus_k || vendor_ == sz_cap_cuda_k || vendor_ == sz_cap_rocm_k ||
                      vendor_ == sz_cap_metal_k,
                  "a stream belongs to a vendor, not to one of its generations");

    sz_capability_t capabilities_ = vendor_;
    sz_stream_t handle_ = nullptr;
    void (*free_)(sz_stream_t) = nullptr; // Null for a borrowed handle

    stream(sz_capability_t capabilities, sz_stream_t handle) noexcept : capabilities_(capabilities), handle_(handle) {}

  public:
    stream() noexcept
        requires(vendor_ == sz_cap_cpus_k)
    = default;
    stream(stream const &) = delete;
    stream &operator=(stream const &) = delete;
    stream(stream &&other) noexcept
        : capabilities_(other.capabilities_), handle_(std::exchange(other.handle_, nullptr)),
          free_(std::exchange(other.free_, nullptr)) {}
    stream &operator=(stream &&other) noexcept {
        if (this != &other) {
            if (free_) free_(handle_);
            capabilities_ = other.capabilities_;
            handle_ = std::exchange(other.handle_, nullptr);
            free_ = std::exchange(other.free_, nullptr);
        }
        return *this;
    }
    ~stream() {
        if (free_) free_(handle_);
    }

    /** Opens a stream on GPU @p ordinal with what it enables, or @c missing_gpu_k past the last. */
    static expected<stream> make(std::size_t ordinal = 0) noexcept
        requires(vendor_ != sz_cap_cpus_k)
    {
        auto const open = [ordinal](auto enabled, auto initialize, auto free) {
            stream result(vendor_, nullptr);
            sz_status_t status = enabled(ordinal, &result.capabilities_);
            if (status == sz_success_k) status = initialize(ordinal, &result.handle_);
            if (status == sz_success_k) result.free_ = free;
            return expected<stream> {std::move(result), static_cast<status_t>(status)};
        };
        if constexpr (vendor_ == sz_cap_cuda_k)
            return open(sz_capabilities_enabled_cuda, sz_stream_init_cuda, sz_stream_free_cuda);
        else if constexpr (vendor_ == sz_cap_rocm_k)
            return open(sz_capabilities_enabled_rocm, sz_stream_init_rocm, sz_stream_free_rocm);
        else return open(sz_capabilities_enabled_metal, sz_stream_init_metal, sz_stream_free_metal);
    }

    /** Wraps @p vendor_stream on GPU @p ordinal with what it enables, or @c missing_gpu_k past the
     *  last. Null is that device's default queue, or on Metal, which has none, a new one of the
     *  library's own. Any other stays the caller's and must outlive this one. */
    static expected<stream> adopt(std::size_t ordinal, void *vendor_stream) noexcept
        requires(vendor_ != sz_cap_cpus_k)
    {
        auto const wrap = [ordinal, vendor_stream](auto enabled, auto adopt, auto free) {
            stream result(vendor_, nullptr);
            sz_status_t status = enabled(ordinal, &result.capabilities_);
            if (status == sz_success_k) status = adopt(ordinal, vendor_stream, &result.handle_);
            if (status == sz_success_k) result.free_ = free;
            return expected<stream> {std::move(result), static_cast<status_t>(status)};
        };
        if constexpr (vendor_ == sz_cap_cuda_k)
            return wrap(sz_capabilities_enabled_cuda, sz_stream_adopt_cuda, sz_stream_free_cuda);
        else if constexpr (vendor_ == sz_cap_rocm_k)
            return wrap(sz_capabilities_enabled_rocm, sz_stream_adopt_rocm, sz_stream_free_rocm);
        else return wrap(sz_capabilities_enabled_metal, sz_stream_adopt_metal, sz_stream_free_metal);
    }

    /** Borrows the library's own @p handle, which the caller frees, and narrows dispatch to
     *  @p capabilities. */
    static stream from_raw(sz_capability_t capabilities, sz_stream_t handle) noexcept { return {capabilities, handle}; }

    sz_capability_t capabilities() const noexcept { return capabilities_; }
    sz_stream_t get() const noexcept { return handle_; }
};

using cpu_stream_t = stream<sz_cap_cpus_k>;
using cuda_stream_t = stream<sz_cap_cuda_k>;
using hip_stream_t = stream<sz_cap_rocm_k>;
using metal_stream_t = stream<sz_cap_metal_k>;

/** The value of a verb run on the default @ref cpu_stream_t, whose mask always holds serial, so
 *  only a kernel left out of the build can fail, and stops the program. */
template <typename value_type_>
value_type_ default_mask_value_(expected<value_type_> const &result) noexcept {
    if (failed(result.status)) std::terminate();
    return result.value;
}

/** Memory only the CUDA device of its stream reads and writes, freed in that stream's order. */
template <typename value_type_>
using cuda_device_allocator =
    stream_allocator_<value_type_, sz_cap_cuda_k, sz_allocator_init_device_cuda, memory_access_t_::device_only_k>;
using cuda_device_allocator_t = cuda_device_allocator<byte_t>;

/** Page-locked RAM, which CUDA copies to and from its devices without staging. */
template <typename value_type_>
using cuda_pinned_allocator =
    stream_allocator_<value_type_, sz_cap_cuda_k, sz_allocator_init_pinned_cuda, memory_access_t_::host_and_device_k>;
using cuda_pinned_allocator_t = cuda_pinned_allocator<byte_t>;

/** Managed memory, which the host reads once the CUDA stream is synchronized. */
template <typename value_type_>
using cuda_unified_allocator =
    stream_allocator_<value_type_, sz_cap_cuda_k, sz_allocator_init_unified_cuda, memory_access_t_::host_and_device_k>;
using cuda_unified_allocator_t = cuda_unified_allocator<byte_t>;

/** Memory only the ROCm device of its stream reads and writes, freed in that stream's order. */
template <typename value_type_>
using hip_device_allocator =
    stream_allocator_<value_type_, sz_cap_rocm_k, sz_allocator_init_device_rocm, memory_access_t_::device_only_k>;
using hip_device_allocator_t = hip_device_allocator<byte_t>;

/** Page-locked RAM, which ROCm copies to and from its devices without staging. */
template <typename value_type_>
using hip_pinned_allocator =
    stream_allocator_<value_type_, sz_cap_rocm_k, sz_allocator_init_pinned_rocm, memory_access_t_::host_and_device_k>;
using hip_pinned_allocator_t = hip_pinned_allocator<byte_t>;

/** Managed memory, which the host reads once the ROCm stream is synchronized. */
template <typename value_type_>
using hip_unified_allocator =
    stream_allocator_<value_type_, sz_cap_rocm_k, sz_allocator_init_unified_rocm, memory_access_t_::host_and_device_k>;
using hip_unified_allocator_t = hip_unified_allocator<byte_t>;

/** Memory of the Metal device of its stream. Its buffers are shared today, but the host is refused
 *  as on every other GPU, so code written for one vendor compiles for all. */
template <typename value_type_>
using metal_device_allocator =
    stream_allocator_<value_type_, sz_cap_metal_k, sz_allocator_init_device_metal, memory_access_t_::device_only_k>;
using metal_device_allocator_t = metal_device_allocator<byte_t>;

/** RAM a Metal device copies to and from without staging, a shared buffer. */
template <typename value_type_>
using metal_pinned_allocator =
    stream_allocator_<value_type_, sz_cap_metal_k, sz_allocator_init_pinned_metal, memory_access_t_::host_and_device_k>;
using metal_pinned_allocator_t = metal_pinned_allocator<byte_t>;

/** A shared buffer, which the host reads once the Metal stream is synchronized. */
template <typename value_type_>
using metal_unified_allocator = stream_allocator_<value_type_, sz_cap_metal_k, sz_allocator_init_unified_metal,
                                                  memory_access_t_::host_and_device_k>;
using metal_unified_allocator_t = metal_unified_allocator<byte_t>;

/** Queues a copy of @p bytes from @p source to @p target on @p stream, each in host or device
 *  memory, with the waits documented by @ref sz_memory_copy_best. */
template <sz_capability_t vendor_ = sz_cap_cpus_k>
status_t memory_copy(void *target, void const *source, std::size_t bytes, stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(sz_memory_copy_best(target, source, bytes, stream.capabilities(), stream.get()));
}

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_DEVICES_HPP_
