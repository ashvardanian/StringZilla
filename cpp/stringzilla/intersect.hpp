/**
 *  @file cpp/stringzilla/intersect.hpp
 *  @author Ash Vardanian
 *  @date December 19, 2023
 *  @brief Positions of the identical strings in two containers, each distinct value once.
 */
#ifndef STRINGZILLA_INTERSECT_HPP_
#define STRINGZILLA_INTERSECT_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include <cstdint> // `std::uint64_t`

#include "stringzilla/intersect.h" // `sz_intersect_best`

#include "stringzilla/sort.hpp" // `sorted_indices`

namespace ashvardanian {
namespace stringzilla {

/**
 *  @brief Locates the positions of identically valued elements in 2 string arrays, emitting each
 *      shared value once, however many duplicates either array holds.
 *  @sa sz_intersect_best
 *
 *  @param[in] first_container The first array of string-like elements.
 *  @param[in] first_extractor Extracts the string from each object of the first array.
 *  @param[in] second_container The second array of string-like elements.
 *  @param[in] second_extractor Extracts the string from each object of the second array.
 *  @param[in] seed Randomizes the internal hash table to resist adversarial inputs.
 *  @param[out] first_positions The caller-owned output span of indices from the first array.
 *  @param[out] second_positions The caller-owned output span of indices from the second array.
 *      Each span must fit at least <tt>min(first.size(), second.size())</tt> entries.
 *  @param[in] allocator Serves the scratch memory of the hash table.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @return The number of matched pairs, valid in the first entries of each output span, with
 *      @c unexpected_dimensions_k if a span is too short, or the status of the kernel.
 */
template <typename first_container_, typename second_container_, a_string_extractor<first_container_> first_extractor_,
          a_string_extractor<second_container_> second_extractor_,
          a_host_accessible_allocator allocator_type_ = std::allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<std::size_t> intersect(                                                          //
    first_container_ const &first_container, first_extractor_ const &first_extractor,     //
    second_container_ const &second_container, second_extractor_ const &second_extractor, //
    std::uint64_t seed,                                                                   //
    std::span<sz_size_t> first_positions, std::span<sz_size_t> second_positions,          //
    allocator_type_ allocator = {},                                                       //
    stream<vendor_> const &stream = {}) noexcept {

    std::size_t const max_count = sz_min_of_two(first_container.size(), second_container.size());
    if (first_positions.size() < max_count || second_positions.size() < max_count)
        return {0, status_t::unexpected_dimensions_k};

    // Pack the arguments into a single structure to reference it from the callback.
    using first_t = strings_args_<first_container_, first_extractor_>;
    using second_t = strings_args_<second_container_, second_extractor_>;
    first_t first_args {first_container, first_extractor};
    second_t second_args {second_container, second_extractor};
    sz_strings_view_t const first_strings = first_args.view(), second_strings = second_args.view();

    sz_size_t intersection_count = 0;
    using sz_alloc_type = sz_allocator_t;
    typename std::allocator_traits<allocator_type_>::template rebind_alloc<char> bytes_allocator(allocator);
    status_t status = with_allocator_(bytes_allocator, [&](sz_alloc_type &c_allocator) {
        return sz_intersect_best(&first_strings, &second_strings, static_cast<sz_u64_t>(seed), &intersection_count,
                                 first_positions.data(), second_positions.data(), &c_allocator, stream.capabilities(),
                                 stream.get());
    });
    return {intersection_count, status};
}

/** The positions of the identical elements in both arrays, as @c intersect finds them. */
template <a_host_accessible_allocator allocator_type_ = std::allocator<char>>
struct intersect_result {
    sorted_indices<allocator_type_> first_offsets;
    sorted_indices<allocator_type_> second_offsets;
};

using intersect_result_t = intersect_result<>;

/**
 *  @brief Locates identical elements in two arrays.
 *  @param[in] first The first array of string-like elements.
 *  @param[in] first_extractor Extracts the string from each object of the first array.
 *  @param[in] second The second array of string-like elements.
 *  @param[in] second_extractor Extracts the string from each object of the second array.
 *  @param[in] seed Randomizes the internal hash table to resist adversarial inputs.
 *  @param[in] allocator Serves the returned indices and the scratch memory of the hash table.
 *  @param[in] stream The calling CPU thread by default, or a device to run on.
 *  @return Two arrays of indices, mapping the elements of the first and the second array that
 *      hold identical values, both empty beside the status of a failure.
 */
template <typename first_type_, typename second_type_, a_string_extractor<first_type_> first_extractor_,
          a_string_extractor<second_type_> second_extractor_,
          a_host_accessible_allocator allocator_type_ = std::allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<intersect_result<allocator_type_>> intersect(                     //
    first_type_ const &first, first_extractor_ const &first_extractor,     //
    second_type_ const &second, second_extractor_ const &second_extractor, //
    std::uint64_t seed = 0, allocator_type_ allocator = {},                //
    stream<vendor_> const &stream = {}) noexcept {

    std::size_t const max_count = sz_min_of_two(first.size(), second.size());
    intersect_result<allocator_type_> offsets {sorted_indices<allocator_type_>(allocator),
                                               sorted_indices<allocator_type_>(allocator)};
    expected<std::size_t> matched {0, offsets.first_offsets.resize_uninitialized(max_count)};
    if (succeeded(matched.status)) matched.status = offsets.second_offsets.resize_uninitialized(max_count);
    if (succeeded(matched.status))
        matched = intersect(first, first_extractor, second, second_extractor, seed,
                            {offsets.first_offsets.data(), max_count}, {offsets.second_offsets.data(), max_count},
                            allocator, stream);
    if (succeeded(matched.status)) matched.status = offsets.first_offsets.resize_uninitialized(matched.value);
    if (succeeded(matched.status)) matched.status = offsets.second_offsets.resize_uninitialized(matched.value);
    if (failed(matched.status)) {
        offsets.first_offsets.clear();
        offsets.second_offsets.clear();
    }
    return {std::move(offsets), matched.status};
}

/** @overload */
template <typename first_type_, typename second_type_,
          a_host_accessible_allocator allocator_type_ = std::allocator<char>, sz_capability_t vendor_ = sz_cap_cpus_k>
expected<intersect_result<allocator_type_>> intersect(first_type_ const &first, second_type_ const &second,
                                                      std::uint64_t seed = 0, allocator_type_ allocator = {},
                                                      stream<vendor_> const &stream = {}) noexcept {
    using first_string_type = typename first_type_::value_type;
    using second_string_type = typename second_type_::value_type;
    static_assert(std::is_convertible<first_string_type, string_view_t>::value,
                  "Each element is hashed through a string_view_t, so it must convert to one");
    static_assert(std::is_convertible<second_string_type, string_view_t>::value,
                  "Each element is hashed through a string_view_t, so it must convert to one");
    return intersect(
        first, [](first_string_type const &s) -> string_view_t { return s; },   //
        second, [](second_string_type const &s) -> string_view_t { return s; }, //
        seed, allocator, stream);
}

} // namespace stringzilla
} // namespace ashvardanian

#endif // STRINGZILLA_INTERSECT_HPP_
