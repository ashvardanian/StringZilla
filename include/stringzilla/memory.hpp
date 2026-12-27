/**
 *  @file include/stringzilla/memory.hpp
 *  @author Ash Vardanian
 *  @date December 27, 2026
 *  @brief The allocator over a C policy bound to a stream.
 */
#ifndef STRINGZILLA_MEMORY_HPP_
#define STRINGZILLA_MEMORY_HPP_

#include <cstddef> // `std::size_t`, `std::ptrdiff_t`

#include <exception>   // `std::terminate`
#include <limits>      // `std::numeric_limits`
#include <new>         // `std::bad_alloc`
#include <type_traits> // `std::true_type`, `std::false_type`

#include "stringzilla/capabilities.h" // `sz_capability_t`, `sz_cap_cpus_k`

#include "stringzilla/types.hpp" // `expected`

namespace ashvardanian {
namespace stringzilla {

template <sz_capability_t vendor_ = sz_cap_cpus_k>
class stream;

/** Allocates @p count elements through @p policy on @p stream, freeing a block off the element's
 *  alignment; null on failure. */
template <typename value_type_>
value_type_ *allocate_aligned_(sz_allocator_t const &policy, sz_stream_t stream, std::size_t count) noexcept {
    count = count ? count : 1;
    if (!policy.allocate || !policy.free || count > (std::numeric_limits<std::size_t>::max)() / sizeof(value_type_))
        return nullptr;
    value_type_ *result = static_cast<value_type_ *>(
        policy.allocate(count * sizeof(value_type_), policy.handle, stream));
    if (!result || reinterpret_cast<sz_size_t>(result) % alignof(value_type_) == 0) return result;
    policy.free(result, count * sizeof(value_type_), policy.handle, stream);
    return nullptr;
}

/** @ref allocate_aligned_ as a standard allocator must, never returning null: a throw of
 *  @c std::bad_alloc on failure, or @c std::terminate in builds without exceptions, as standard
 *  libraries do. The library's own containers call @c allocate_nothrow instead. */
template <typename value_type_>
value_type_ *allocate_or_throw_(sz_allocator_t const &policy, sz_stream_t stream, std::size_t count) {
    value_type_ *result = allocate_aligned_<value_type_>(policy, stream, count);
    if (!result) {
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
        throw std::bad_alloc();
#else
        std::terminate();
#endif
    }
    return result;
}

/** Who reads and writes the blocks of a @ref stream_allocator_ . */
enum class memory_access_t_ { host_and_device_k, device_only_k };

/**
 *  @brief Allocator over the blocks of a C policy, handed out on the stream it was made from.
 *  @tparam value_type_ Value type to allocate.
 *  @tparam vendor_ Whose streams it takes, @c sz_cap_cuda_k for one.
 *  @tparam init_ The C function filling the policy, or null when the caller brings one.
 *  @tparam access_ Who reads and writes the blocks.
 *
 *  On failure @c allocate throws, as standard containers need, and @c allocate_nothrow returns
 *  @c nullptr instead. Containers hold and move blocks the host can't access, but refuse to compile
 *  what would read or write them.
 *
 *  Blocks only the device reaches free behind the work queued on the stream, without waiting, so it
 *  must outlive them, and equality compares its handle. Blocks the host reaches name no stream to
 *  free, so they wait for all work on their device and may outlive theirs.
 */
template <typename value_type_, sz_capability_t vendor_, sz_status_t (*init_)(sz_allocator_t *),
          memory_access_t_ access_>
struct stream_allocator_ {
    static constexpr sz_capability_t vendor_k = vendor_;
    static constexpr bool host_accessible_k = access_ == memory_access_t_::host_and_device_k;
    using value_type = value_type_;
    using pointer = value_type *;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_copy_assignment = std::false_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    sz_allocator_t policy {};
    sz_capability_t capabilities = vendor_;
    sz_stream_t handle = nullptr;

    template <typename other_type_>
    struct rebind {
        using other = stream_allocator_<other_type_, vendor_, init_, access_>;
    };

    constexpr stream_allocator_() noexcept = default;
    constexpr stream_allocator_(sz_allocator_t const &policy, sz_stream_t handle = nullptr,
                                sz_capability_t capabilities = vendor_) noexcept
        : policy(policy), capabilities(capabilities), handle(handle) {}
    template <typename other_type_>
    constexpr stream_allocator_(stream_allocator_<other_type_, vendor_, init_, access_> const &other) noexcept
        : policy(other.policy), capabilities(other.capabilities), handle(other.handle) {}

    /** Allocates on @p stream, or @c missing_gpu_k without its GPU. A null handle is the vendor's
     *  default, which memory only the device reaches refuses with the same status. */
    static expected<stream_allocator_> make(stream<vendor_> const &stream) noexcept
        requires(!std::is_same_v<stream_allocator_, stream_allocator_<value_type_, vendor_, nullptr, access_>>)
    {
        sz_allocator_t policy {};
        sz_status_t const status = host_accessible_k || stream.get() ? init_(&policy) : sz_missing_gpu_k;
        return {stream_allocator_(policy, stream.get(), stream.capabilities()), static_cast<status_t>(status)};
    }

    value_type *allocate(size_type count) const
        requires host_accessible_k
    {
        return allocate_or_throw_<value_type>(policy, handle, count);
    }

    /** @ref allocate for the status-returning containers: null on failure, in every build. */
    value_type *allocate_nothrow(size_type count) const noexcept {
        return allocate_aligned_<value_type>(policy, handle, count);
    }
    void deallocate(pointer start, size_type count) const noexcept {
        if (!start) return;
        // A free reads the stream it names, which blocks the host writes may outlive.
        sz_stream_t const queue = host_accessible_k ? nullptr : handle;
        policy.free(start, (count ? count : 1) * sizeof(value_type), policy.handle, queue);
    }

    template <typename other_type_>
    bool operator==(stream_allocator_<other_type_, vendor_, init_, access_> const &other) const noexcept {
        return policy.allocate == other.policy.allocate && policy.free == other.policy.free &&
               policy.handle == other.policy.handle && (host_accessible_k || handle == other.handle);
    }
};

/** Adapts any C policy whose blocks the host reaches, such as an arena, allocating on a stream or
 *  null and freeing on null. */
template <typename value_type_>
using policy_allocator = stream_allocator_<value_type_, sz_cap_cpus_k, nullptr, memory_access_t_::host_and_device_k>;

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_MEMORY_HPP_
