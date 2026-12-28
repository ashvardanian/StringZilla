/**
 *  @file include/stringzilla/memory.hpp
 *  @author Ash Vardanian
 *  @date December 27, 2026
 *  @brief The allocator over a C policy bound to a stream.
 */
#ifndef STRINGZILLA_MEMORY_HPP_
#define STRINGZILLA_MEMORY_HPP_

#include <cstddef> // `std::size_t`, `std::ptrdiff_t`

#include <limits>      // `std::numeric_limits`
#include <type_traits> // `std::true_type`

#include "stringzilla/capabilities.h" // `sz_capability_t`, `sz_cap_cpus_k`

#include "stringzilla/types.hpp" // `expected`

namespace ashvardanian {
namespace stringzilla {

template <sz_capability_t vendor_ = sz_cap_cpus_k>
class stream;

/** Who reads and writes the blocks of a @ref stream_allocator_ . */
enum class memory_access_t_ { host_and_device_k, device_only_k };

/**
 *  @brief Allocator over the blocks of a C policy, handed out on the stream it was made from.
 *  @tparam value_type_ Value type to allocate.
 *  @tparam vendor_ Whose streams it takes, @c sz_cap_cuda_k for one.
 *  @tparam init_ The C function filling the policy, or null when the caller brings one.
 *  @tparam access_ Who reads and writes the blocks.
 *
 *  Allocation returns @c nullptr on failure instead of throwing, so most standard containers refuse
 *  to compile over it; @c std::basic_string and @c std::vector<bool> skip that check, and must not
 *  use it either. Our own containers hold and move blocks the host can't access, but refuse to
 *  compile what would read or write them.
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
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;

    sz_allocator_t policy {};
    sz_stream_t handle = nullptr;

    template <typename other_type_>
    struct rebind {
        using other = stream_allocator_<other_type_, vendor_, init_, access_>;
    };

    constexpr stream_allocator_() noexcept = default;
    constexpr stream_allocator_(sz_allocator_t const &policy, sz_stream_t handle = nullptr) noexcept
        : policy(policy), handle(handle) {}
    template <typename other_type_>
    constexpr stream_allocator_(stream_allocator_<other_type_, vendor_, init_, access_> const &other) noexcept
        : policy(other.policy), handle(other.handle) {}

    /** Allocates on @p stream, or @c missing_gpu_k without its GPU. A null handle allocates memory
     *  the host reaches on the current device, and gets the same status for memory it doesn't. */
    static expected<stream_allocator_> make(stream<vendor_> const &stream) noexcept
        requires(!std::is_same_v<stream_allocator_, stream_allocator_<value_type_, vendor_, nullptr, access_>>)
    {
        sz_allocator_t policy {};
        sz_status_t const status = host_accessible_k || stream.get() ? init_(&policy) : sz_missing_gpu_k;
        return {stream_allocator_(policy, stream.get()), static_cast<status_t>(status)};
    }

    [[nodiscard]] value_type *allocate(size_type count) const noexcept {
        if (!policy.allocate || !policy.free || count > (std::numeric_limits<std::size_t>::max)() / sizeof(value_type))
            return nullptr;
        count = count ? count : 1;
        void *result = policy.allocate(count * sizeof(value_type), policy.handle, handle);
        if (!result || reinterpret_cast<std::size_t>(result) % alignof(value_type) == 0)
            return static_cast<value_type *>(result);
        policy.free(result, count * sizeof(value_type), policy.handle, handle);
        return nullptr;
    }
    void deallocate(value_type *start, size_type count) const noexcept {
        if (!start) return;
        // A free reads the stream it names, which blocks the host writes may outlive.
        sz_stream_t const queue = host_accessible_k ? nullptr : handle;
        policy.free(start, (count ? count : 1) * sizeof(value_type), policy.handle, queue);
    }

    /** Refuses standard containers, which write through the null of a failed @c allocate . */
    template <typename element_type_, typename... arguments_types_>
    void construct(element_type_ *, arguments_types_ &&...) const noexcept {
        static_assert(sizeof(element_type_) == 0, "Standard containers don't check for null, use sz::vector");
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
