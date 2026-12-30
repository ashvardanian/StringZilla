/**
 *  @file test/sort.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2024
 *  @brief Sequence sort equivalence/backends/algorithms and intersection tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(STRINGZILLA_DEBUG)
#undef STRINGZILLA_DEBUG
#endif
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

/*  Include the StringZilla headers before anything else, to intercept missing @c #include
 *  directives and other issues. */
#include "stringzilla/stringzilla.h"   // `sz_sort_order_best`, `sz_size_t`
#include "stringzilla/stringzilla.hpp" // `sz::sort_order`, `sz::intersect`

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h> // `__asan_poison_memory_region`
#endif

#include <cstdio>  // `stderr`
#include <cstring> // `std::memcpy`

#include <algorithm>     // `std::transform`
#include <numeric>       // `std::accumulate`
#include <random>        // `std::random_device`
#include <set>           // `std::set`
#include <string>        // `std::string`
#include <string_view>   // `std::string_view`
#include <unordered_set> // `std::unordered_set`
#include <vector>        // `std::vector`

#include <fmt/format.h> // `fmt::format`

#include "cross.hpp"   // `sort_backend_t`, `check_sort_unit_`, `check_intersect_unit_`
#include "harness.hpp" // `random_string`, `case_stream_key`

namespace ashvardanian::stringzilla::test {
using sz::literals::operator""_sv; // for `sz::string_view_t`
using sz::literals::operator""_bs; // for `sz::byteset_t`

using namespace std::literals; // for ""sv

#pragma region Helpers

/** The dispatched byte and uncased arg-sorts, in the shape of their capability kernels. */
static sort_backend_t const sort_dispatched {"dispatched", cpu_best<sz_sort_order_best>,
                                             cpu_best<sz_sort_uncased_order_best>};

#pragma endregion Helpers

#pragma region Unit

/**
 *  @brief Known-answer and coverage tests for the strings sort and intersect family.
 *
 *  Exercises each function through the dispatched C API with automatic kernel resolution and
 *  through the C++ @c sz::sort_order and @c sz::intersect wrappers, so a regression that the
 *  serial-vs-SIMD agreement tests would miss - because both share the same wrong ordering - is
 *  still caught against an external ground truth. The randomized sweeps against @c std::stable_sort
 *  live in @c test_sort_reference_equivalence, as this tier costs the same at any multiplier.
 */
void test_sort_unit() {
    using order_t = std::vector<sz_size_t>;

    // Byte arg-sort: {"banana","apple","cherry"} sorts lexicographically to {1, 0, 2}, and uncased
    // {"Banana","apple"} case-folds to {"banana","apple"}, ordering them {1, 0}.
    check_sort_unit_(sort_dispatched);
    auto const [fruit_order, fruit_status] = sz::sort_order(std::vector<std::string> {"banana", "apple", "cherry"});
    auto const [uncased_order, uncased_status] = sz::sort_uncased_order(std::vector<std::string> {"Banana", "apple"});
    expect_true(sz::succeeded(fruit_status) && sz::succeeded(uncased_status));
    expect_equal(order_t(fruit_order.begin(), fruit_order.end()), order_t({1u, 0u, 2u}));
    expect_equal(order_t(uncased_order.begin(), uncased_order.end()), order_t({1u, 0u}));

    // Intersection: {"apple","banana","cherry"} vs {"cherry","date","banana"} share {"banana","cherry"}.
    {
        std::vector<std::string> const first = {"apple", "banana", "cherry"};
        std::vector<std::string> const second = {"cherry", "date", "banana"};

        // The matched pairs by (first index, second index) are banana=(1,2) and cherry=(2,0), in an
        // unspecified order, so they are compared as a set.
        std::set<intersect_match_t> const expected_pairs = {{1u, 2u}, {2u, 0u}};

        auto const [result, status] = sz::intersect(first, second);
        expect_true(sz::succeeded(status));
        if (!expect_true(result.first_offsets.size() == 2u && result.second_offsets.size() == 2u)) return;
        std::set<intersect_match_t> wrapper_pairs;
        for (std::size_t index = 0; index != result.first_offsets.size(); ++index)
            wrapper_pairs.insert({result.first_offsets[index], result.second_offsets[index]});
        expect_equal(wrapper_pairs, expected_pairs);
    }

    // The span overloads fill caller-sized outputs; `intersect` also returns its match count.
    {
        auto as_view = [](std::string const &s) -> sz::string_view_t { return {s.data(), s.size()}; };

        std::vector<std::string> const fruits = {"banana", "apple", "cherry"};
        order_t order(fruits.size());
        expect_equal(sz::sort_order(fruits, as_view, {order.data(), order.size()}), sz::status_t::success_k);
        expect_equal(order, order_t({1u, 0u, 2u}));
        expect_equal(sz::sort_uncased_order(fruits, as_view, {order.data(), order.size()}), sz::status_t::success_k);
        expect_equal(order, order_t({1u, 0u, 2u}));

        // An output shorter than the collection is refused in release builds too, not written past.
        order_t short_order(fruits.size() - 1);
        expect_equal(sz::sort_order(fruits, as_view, {short_order.data(), short_order.size()}),
                     sz::status_t::unexpected_dimensions_k);

        std::vector<std::string> const first = {"apple", "banana", "cherry"};
        std::vector<std::string> const second = {"cherry", "date", "banana"};
        std::size_t const capacity = min_of(first.size(), second.size());
        order_t first_positions(capacity), second_positions(capacity);
        auto const [matched, status] = sz::intersect( //
            first, as_view, second, as_view, /*seed*/ 0u, {first_positions.data(), first_positions.size()},
            {second_positions.data(), second_positions.size()});
        if (!expect_true(sz::succeeded(status))) return;
        expect_equal(matched, 2u);
        std::set<intersect_match_t> low_level_pairs;
        for (std::size_t index = 0; index != matched; ++index)
            low_level_pairs.insert({first_positions[index], second_positions[index]});
        std::set<intersect_match_t> const expected_low_level = {{1u, 2u}, {2u, 0u}};
        expect_equal(low_level_pairs, expected_low_level);
    }

    // Basic tests with predetermined orders.
    auto const [sorted_order, sorted_status] = sz::sort_order(std::vector<std::string>({"a", "b", "c", "d"}));
    auto const [rotated_order, rotated_status] = sz::sort_order(std::vector<std::string>({"b", "c", "d", "a"}));
    auto const [swapped_order, swapped_status] = sz::sort_order(std::vector<std::string>({"b", "a", "d", "c"}));
    expect_true(sz::succeeded(sorted_status) && sz::succeeded(rotated_status) && sz::succeeded(swapped_status));
    expect_equal(order_t(sorted_order.begin(), sorted_order.end()), order_t({0u, 1u, 2u, 3u}));
    expect_equal(order_t(rotated_order.begin(), rotated_order.end()), order_t({3u, 0u, 1u, 2u}));
    expect_equal(order_t(swapped_order.begin(), swapped_order.end()), order_t({1u, 0u, 3u, 2u}));

    // A failed sort answers nothing, never the strings in their original order.
    sz::cpu_stream_t const kernelless = sz::cpu_stream_t::from_raw(0, nullptr);
    auto const [failed_order, failed_status] = sz::sort_order(
        std::vector<std::string>({"b", "a"}), 0, sort_direction_t::ascending_k, std::allocator<char>(), kernelless);
    expect_equal(failed_status, sz::status_t::missing_kernel_k);
    expect_equal(failed_order.size(), 0u);

    // Single character vs multi-character strings
    auto const [length_order, length_status] = sz::sort_order(std::vector<std::string>({"aa", "a", "aaa", "aa"}));
    expect_true(sz::succeeded(length_status));
    expect_equal(order_t(length_order.begin(), length_order.end()), order_t({1u, 0u, 3u, 2u}));

    // Mix of short and long strings with common prefixes
    std::vector<std::string> const prefixed_words = {"test", "t", "testing", "te", "tests", "testify", "tea", "team"};
    auto const [prefix_order, prefix_status] = sz::sort_order(prefixed_words);
    expect_true(sz::succeeded(prefix_status));
    expect_equal(order_t(prefix_order.begin(), prefix_order.end()), order_t({1u, 3u, 6u, 7u, 0u, 5u, 2u, 4u}));

    // A prefix spanning dozens of pgram windows, so only the numeric tail decides the order.
    {
        std::vector<std::string> shared_prefix;
        for (std::size_t i = 0; i < 33; ++i) shared_prefix.push_back(std::string(400, 'a') + std::to_string(i));
        order_t expected(shared_prefix.size());
        std::iota(expected.begin(), expected.end(), 0u);
        std::sort(expected.begin(), expected.end(),
                  [&](sz_size_t first, sz_size_t second) { return shared_prefix[first] < shared_prefix[second]; });
        auto const [ascending_order, ascending_status] = sz::sort_order(shared_prefix);
        auto const [folded_order, folded_status] = sz::sort_uncased_order(shared_prefix);
        auto const [descending_order, descending_status] = sz::sort_order(shared_prefix, 0,
                                                                          sort_direction_t::descending_k);
        expect_true(sz::succeeded(ascending_status) && sz::succeeded(folded_status) &&
                    sz::succeeded(descending_status));
        expect_equal(order_t(ascending_order.begin(), ascending_order.end()), expected);
        expect_equal(order_t(folded_order.begin(), folded_order.end()), expected);
        std::reverse(expected.begin(), expected.end());
        expect_equal(order_t(descending_order.begin(), descending_order.end()), expected);
    }

    // Single character vs multi-character strings with varied patterns
    auto const [pattern_order, pattern_status] = sz::sort_order(std::vector<std::string>(
        {"zebra", "z", "zoo", "zip", "zap", "a", "apple", "ant", "ark", "mango", "m", "maple"}));
    expect_true(sz::succeeded(pattern_status));
    expect_equal(order_t(pattern_order.begin(), pattern_order.end()),
                 order_t({5u, 7u, 6u, 8u, 10u, 9u, 11u, 1u, 4u, 0u, 3u, 2u}));

    // Numeric-like strings of varying lengths
    std::vector<std::string> const numerals = {"100", "1", "10", "1000", "11", "111", "101", "110"};
    auto const [numeric_order, numeric_status] = sz::sort_order(numerals);
    expect_true(sz::succeeded(numeric_status));
    expect_equal(order_t(numeric_order.begin(), numeric_order.end()), order_t({1u, 2u, 0u, 3u, 6u, 4u, 7u, 5u}));

    // Real names with varied lengths and prefixes
    auto const [name_order, name_status] = sz::sort_order(
        std::vector<std::string>({"Anna", "Andrew", "Alex", "Bob", "Bobby", "Charlie", "Chris", "David", "Dan"}));
    expect_true(sz::succeeded(name_status));
    expect_equal(order_t(name_order.begin(), name_order.end()), order_t({2u, 1u, 0u, 3u, 4u, 5u, 6u, 8u, 7u}));
}

/** Known-answer intersection pairs through the dispatched API and the C++ wrapper. */
void test_intersect_unit() {
    check_intersect_unit_(cpu_best<sz_intersect_best>);

    using result_t = sz::intersect_result_t;

    // The mapping aren't guaranteed to be in any specific order, so we will sort them for comparisons.
    using index_pairs_t = std::set<intersect_match_t>;
    auto to_pairs = [](result_t const &result) -> index_pairs_t {
        index_pairs_t pairs;
        for (std::size_t i = 0; i < result.first_offsets.size(); ++i)
            pairs.insert({result.first_offsets[i], result.second_offsets[i]});
        return pairs;
    };

    // Predetermined simple cases
    {
        std::vector<std::string> abcd({"a", "b", "c", "d"});
        std::vector<std::string> dcba({"d", "c", "b", "a"});
        std::vector<std::string> abs({"a", "b", "s"});
        std::vector<std::string> empty;
        // Empty sets
        {
            auto const [both_empty, both_empty_status] = sz::intersect(empty, empty);
            auto const [right_empty, right_empty_status] = sz::intersect(abcd, empty);
            expect_true(sz::succeeded(both_empty_status) && sz::succeeded(right_empty_status));
            expect_true(both_empty.first_offsets.size() == 0 && both_empty.second_offsets.size() == 0);
            expect_true(right_empty.first_offsets.size() == 0 && right_empty.second_offsets.size() == 0);
        }
        // Identity check
        {
            auto const [result, intersect_status] = sz::intersect(abcd, abcd);
            expect_true(sz::succeeded(intersect_status));
            expect_true(result.first_offsets.size() == 4 && result.second_offsets.size() == 4);
            expect_equal(to_pairs(result), index_pairs_t({{0u, 0u}, {1u, 1u}, {2u, 2u}, {3u, 3u}}));
        }
        // Identical size, different order
        {
            auto const [result, intersect_status] = sz::intersect(abcd, dcba);
            expect_true(sz::succeeded(intersect_status));
            expect_true(result.first_offsets.size() == 4 && result.second_offsets.size() == 4);
            expect_equal(to_pairs(result), index_pairs_t({{0u, 3u}, {1u, 2u}, {2u, 1u}, {3u, 0u}}));
        }
        // Different sets
        {
            auto const [result, intersect_status] = sz::intersect(abcd, abs);
            expect_true(sz::succeeded(intersect_status));
            expect_true(result.first_offsets.size() == 2 && result.second_offsets.size() == 2);
            expect_equal(to_pairs(result), index_pairs_t({{0u, 0u}, {1u, 1u}}));
        }
    }
}

/**
 *  @brief Randomized intersection sizes against @c sz::intersect, across dataset sizes and shapes.
 *
 *  Lives here rather than in @c test_intersect_unit because it draws fresh corpora every run: the
 *  @c _unit tier has to cost the same at every multiplier, and these sweeps are exactly the part
 *  that does not.
 */
void test_intersect_equivalence() {
    split_mix_generator_t generator {case_stream_key()};

    struct {
        std::size_t min_length;
        std::size_t max_length;
        std::size_t count_strings;
    } experiments[] = {
        {10, 10, 100},
        {15, 15, 1000},
        {5, 30, 2000},
    };
    for (auto experiment : experiments) {
        std::unordered_set<std::string> random_strings;
        while (random_strings.size() < experiment.count_strings)
            random_strings.insert(sz::test::random_string(
                generator, experiment.min_length + generator() % (experiment.max_length - experiment.min_length + 1),
                "ab"));

        std::vector<std::string> all_strings(random_strings.begin(), random_strings.end());
        std::vector<std::string> first_half(all_strings.begin(), all_strings.begin() + all_strings.size() / 2);

        // Try different joins
        auto const [result, intersect_status] = sz::intersect(all_strings, first_half);
        expect_true(sz::succeeded(intersect_status));
        expect_true(
            result.first_offsets.size() == first_half.size() && result.second_offsets.size() == first_half.size(),
            "A subset intersected with its superset must recover the whole subset");
    }
}

#pragma endregion Unit

/**
 *  @brief Randomized sorting against a @c std::stable_sort reference, over many sizes and shapes.
 *
 *  Lives here rather than in @c test_sort_unit because it draws fresh corpora every run: the
 *  @c _unit tier has to cost the same at every multiplier, and these sweeps are exactly the part
 *  that does not.
 */
void test_sort_reference_equivalence() {
    split_mix_generator_t generator {case_stream_key()};
    using order_t = std::vector<sz_size_t>;

    // Sizes scale with the multiplier, as this tier's contract requires. The largest crosses 100k strings
    // to exercise the large-input partitioning path.
    std::size_t const dataset_sizes[] = {10u, 100u, 1000u, 10000u, 100000u};
    std::size_t const experiment_count = scaled_iterations(10);

    // Test on long strings of identical length.
    for (std::size_t string_length : {5u, 25u}) {
        for (std::size_t dataset_size : dataset_sizes) {
            std::vector<std::string> dataset;
            dataset.reserve(dataset_size);
            for (std::size_t i = 0; i < dataset_size; ++i)
                dataset.push_back(sz::test::random_string(generator, string_length, "ab"));

            for (std::size_t experiment_index = 0; experiment_index < experiment_count; ++experiment_index) {
                std::shuffle(dataset.begin(), dataset.end(), generator);
                auto const [order, sort_status] = sz::sort_order(dataset);
                expect_true(sz::succeeded(sort_status));
                for (std::size_t i = 1; i < dataset.size(); ++i)
                    expect_true(dataset[order[i - 1]] <= dataset[order[i]], "sort_order output is not sorted");
            }
        }
    }

    // Test on random very small strings of varying lengths, likely with many equal inputs.
    for (std::size_t dataset_size : dataset_sizes) {
        std::vector<std::string> dataset;
        dataset.reserve(dataset_size);
        for (std::size_t i = 0; i < dataset_size; ++i)
            dataset.push_back(sz::test::random_string(generator, i % 6, "ab"));

        for (std::size_t experiment_index = 0; experiment_index < experiment_count; ++experiment_index) {
            std::shuffle(dataset.begin(), dataset.end(), generator);
            auto const [order, sort_status] = sz::sort_order(dataset);
            expect_true(sz::succeeded(sort_status));
            for (std::size_t i = 1; i < dataset_size; ++i) {
                expect_true(dataset[order[i - 1]] <= dataset[order[i]], "sort_order output is not sorted");
            }
        }
    }

    // Test on random strings of varying lengths.
    for (std::size_t dataset_size : dataset_sizes) {
        std::vector<std::string> dataset;
        dataset.reserve(dataset_size);
        constexpr std::size_t min_length = 6;
        for (std::size_t i = 0; i < dataset_size; ++i)
            dataset.push_back(sz::test::random_string(generator, min_length + i % 32, "ab"));

        for (std::size_t experiment_index = 0; experiment_index < experiment_count; ++experiment_index) {
            std::shuffle(dataset.begin(), dataset.end(), generator);
            auto const [order, sort_status] = sz::sort_order(dataset);
            expect_true(sz::succeeded(sort_status));
            for (std::size_t i = 1; i < dataset_size; ++i) {
                expect_true(dataset[order[i - 1]] <= dataset[order[i]], "sort_order output is not sorted");
            }
        }
    }

    // Test on random strings of varying lengths with zero characters.
    for (std::size_t dataset_size : dataset_sizes) {
        std::vector<std::string> dataset;
        dataset.reserve(dataset_size);
        for (std::size_t i = 0; i < dataset_size; ++i)
            dataset.push_back(sz::test::random_string(generator, i % 32, std::string_view("ab\0", 3)));

        for (std::size_t experiment_index = 0; experiment_index < experiment_count; ++experiment_index) {
            std::shuffle(dataset.begin(), dataset.end(), generator);
            auto const [order, sort_status] = sz::sort_order(dataset);
            expect_true(sz::succeeded(sort_status));
            for (std::size_t i = 1; i < dataset_size; ++i) {
                expect_true(dataset[order[i - 1]] <= dataset[order[i]], "sort_order output is not sorted");
            }
        }
    }

    // Stability, reverse, top-K, and uncased coverage against `std::stable_sort` references.
    auto compare_bytes = [](std::string const &a, std::string const &b) -> int {
        std::size_t const min_length = a.size() < b.size() ? a.size() : b.size();
        for (std::size_t i = 0; i < min_length; ++i) {
            unsigned char const ca = (unsigned char)a[i], cb = (unsigned char)b[i];
            if (ca != cb) return ca < cb ? -1 : 1;
        }
        return a.size() == b.size() ? 0 : (a.size() < b.size() ? -1 : 1);
    };
    auto fold_string = [](std::string const &s) -> std::string {
        std::vector<char> destination(s.size() * 3 + 4);
        std::size_t const folded_length = kernel_result<sz_size_t>(cpu_best<sz_utf8_uncased_fold_best>, s.data(),
                                                                   s.size(), destination.data());
        return std::string(destination.data(), folded_length);
    };

    // A duplicate-heavy, mixed-case, multi-script dataset exercising every new knob.
    std::vector<std::string> mixed;
    {
        char const *seed_words[] = {"apple",  "Apple",   "APPLE",  "banana", "BANANA", "ab",     "AB", "Ab", "aB",
                                    "straße", "STRASSE", "Straße", "Привет", "привет", "ПРИВЕТ", "",   "a",  "A"};
        for (std::size_t repeat = 0; repeat < 200; ++repeat)
            for (char const *word : seed_words) mixed.push_back(word);
        for (std::size_t i = 0; i < 4000; ++i) mixed.push_back(sz::test::random_string(generator, i % 6, "abc"));
        std::shuffle(mixed.begin(), mixed.end(), generator);
    }
    std::size_t const mixed_count = mixed.size();
    auto is_permutation = [&](std::span<sz_size_t const> order) {
        std::vector<char> seen(mixed_count, 0);
        for (auto idx : order) {
            if (idx >= mixed_count || seen[idx]) return false;
            seen[idx] = 1;
        }
        return order.size() == mixed_count;
    };
    auto reference_order = [&](std::vector<std::string> const &keys, sort_direction_t direction) {
        order_t reference(mixed_count);
        std::iota(reference.begin(), reference.end(), 0u);
        std::stable_sort(reference.begin(), reference.end(), [&](sz_size_t a, sz_size_t b) {
            int const ordering = compare_bytes(keys[a], keys[b]);
            if (ordering != 0) return direction == sort_direction_t::descending_k ? ordering > 0 : ordering < 0;
            return a < b; // Equal keys stay ascending by original index in both directions.
        });
        return reference;
    };

    // Ascending and descending must match a byte-key stable sort exactly.
    auto const [ascending_order, ascending_status] = sz::sort_order(mixed);
    auto const [descending_order, descending_status] = sz::sort_order(mixed, 0, sort_direction_t::descending_k);
    expect_true(sz::succeeded(ascending_status) && sz::succeeded(descending_status));
    expect_true(is_permutation(ascending_order), "sort_order output is not a permutation");
    expect_equal(order_t(ascending_order.begin(), ascending_order.end()),
                 reference_order(mixed, sort_direction_t::ascending_k),
                 "Ascending sort_order disagrees with the stable-sort reference");
    expect_equal(order_t(descending_order.begin(), descending_order.end()),
                 reference_order(mixed, sort_direction_t::descending_k),
                 "Descending sort_order disagrees with the stable-sort reference");

    // Top-K must reproduce the value-prefix of the full sort and stay a permutation.
    for (std::size_t top_count : {std::size_t(1), std::size_t(50), std::size_t(777), mixed_count}) {
        for (sort_direction_t direction : {sort_direction_t::ascending_k, sort_direction_t::descending_k}) {
            auto const [got, top_status] = sz::sort_order(mixed, top_count, direction);
            expect_true(sz::succeeded(top_status));
            order_t const reference = reference_order(mixed, direction);
            expect_true(is_permutation(got), "Top-K sort_order output is not a permutation");
            std::size_t const head = top_count < mixed_count ? top_count : mixed_count;
            for (std::size_t i = 0; i < head; ++i)
                expect_equal(mixed[got[i]], mixed[reference[i]], "Top-K prefix disagrees with the full sort");
        }
    }

    // Uncased sort must match folding every string then byte-stable-sorting.
    std::vector<std::string> folded(mixed_count);
    for (std::size_t i = 0; i < mixed_count; ++i) folded[i] = fold_string(mixed[i]);
    auto const [folded_ascending_order, folded_ascending_status] = sz::sort_uncased_order(mixed);
    auto const [folded_descending_order, folded_descending_status] = sz::sort_uncased_order(
        mixed, 0, sort_direction_t::descending_k);
    expect_true(sz::succeeded(folded_ascending_status) && sz::succeeded(folded_descending_status));
    expect_equal(order_t(folded_ascending_order.begin(), folded_ascending_order.end()),
                 reference_order(folded, sort_direction_t::ascending_k),
                 "Ascending sort_uncased_order disagrees with the folded stable-sort reference");
    expect_equal(order_t(folded_descending_order.begin(), folded_descending_order.end()),
                 reference_order(folded, sort_direction_t::descending_k),
                 "Descending sort_uncased_order disagrees with the folded stable-sort reference");
}

#pragma region Safety

/** Degenerate inputs through the dispatched arg-sorts, whose output must stay a permutation. */
void test_sort_safety() { check_sort_safety_(sort_dispatched); }

#pragma endregion Safety

#pragma region Drivers

/** Holds the dispatched arg-sorts to serial across the ascending, descending, and top-K modes. */
void test_sort_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_sort_equivalence_(generator, sort_dispatched);
}

#pragma endregion Drivers

} // namespace ashvardanian::stringzilla::test
