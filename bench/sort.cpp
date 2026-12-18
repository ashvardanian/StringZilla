
/**
 *  @file bench/sort.cpp
 *  @author Ash Vardanian
 *  @date June 26, 2023
 *  @brief Benchmarks sorting, partitioning, and merging operations on string collections.
 *
 *  Times the sorting and intersection dispatch points over the English words, against the STL and
 *  @c qsort. Every capability's kernels, and the pgram sorts only the tier headers define, are
 *  timed against the serial ones by the `cross_<arch>.cpp` files.
 *
 *  Memory-bound: sort cost is dominated by cache-missing permutation over the whole collection, so
 *  it reads the whole file by default.
 *
 *  Benchmarks include:
 *  - String collection sorting algorithms - @b argsort.
 *  - String collection intersections - @b intersect.
 *
 *  For sorting, the number of operations per second are reported as the worst-case time complexity
 *  of a comparison-based sorting algorithm, meaning O(N × log(N)) for N elements. For
 *  intersections, the number of operations is estimated as the total number of characters in the
 *  two input collections combined.
 *
 *  Here are a few build & run commands:
 *
 *  @code{.sh}
 *  cmake -D STRINGZILLA_BUILD_BENCH=1 -D CMAKE_BUILD_TYPE=Release -B build_release
 *  cmake --build build_release --config Release --target stringzilla_bench
 *  STRINGWARS_DATASET=leipzig1M.txt STRINGWARS_TOKENS=words STRINGWARS_FILTER='sort|intersect' \
 *  build_release/stringzilla_bench
 *  @endcode
 *
 *  Alternatively, if you really want to stress-test a very specific function on a certain size
 *  inputs, like all Skylake-X and newer kernels on a boundary-condition input length of 64 bytes
 *  (exactly 1 cache line), your last command may look like:
 *
 *  @code{.sh}
 *  STRINGWARS_DATASET=leipzig1M.txt STRINGWARS_TOKENS=64 STRINGWARS_FILTER=skylake
 *  STRINGZILLA_STRESS=1 STRINGZILLA_STRESS_TIME_LIMIT=120s STRINGZILLA_STRESS_DIR=logs
 *  build_release/stringzilla_bench
 *  @endcode
 *
 *  Unlike the full-blown StringWars, it doesn't use any external frameworks like Criterion or
 *  Google Benchmark. This file is the sibling of `find.cpp`, `token.cpp`, and `strings.cpp`.
 */
#include <memory>        // `std::memcpy`
#include <numeric>       // `std::iota`
#include <unordered_set> // `std::unordered_set`

#include <fmt/format.h> // `fmt::println`

#include "cross.hpp" // `permute_t`

#if STRINGZILLA_OS_LINUX_ && defined(_GNU_SOURCE)
#include <stdlib.h> // `qsort_r`
#endif

namespace ashvardanian::stringzilla::bench {

#if STRINGZILLA_OS_LINUX_ && defined(_GNU_SOURCE) && !defined(__BIONIC__)
#define STRINGZILLA_HAS_QSORT_R_ 1
#else
#define STRINGZILLA_HAS_QSORT_R_ 0
#endif
#if defined(_MSC_VER)
#define STRINGZILLA_HAS_QSORT_S_ 1
#else
#define STRINGZILLA_HAS_QSORT_S_ 0
#endif

#pragma region C Callbacks

#if STRINGZILLA_HAS_QSORT_R_ || STRINGZILLA_HAS_QSORT_S_

/**
 *  @brief Callback function for the @b qsort_r re-entrant sorting function.
 *  @note The @c qsort_r function is not available on all platforms, and is not in the C standard.
 */
#if defined(_MSC_VER)
int _get_qsort_order(void *arg, void const *a, void const *b) {
#else
int _get_qsort_order(void const *a, void const *b, void *arg) {
#endif
    tokens_t const &strings = *(tokens_t const *)arg;
    sz_size_t const index_a = *(sz_size_t const *)a;
    sz_size_t const index_b = *(sz_size_t const *)b;
    std::string_view const string_a = strings[index_a], string_b = strings[index_b];

    int result = strncmp(string_a.data(), string_b.data(), min_of(string_a.size(), string_b.size()));
    return result ? result : (int)(string_a.size() - string_b.size());
}

#endif

#pragma endregion

#pragma region Sorting Benchmarks

struct argsort_strings_via_std_t {
    tokens_t const &input;
    permute_t &output;

    argsort_strings_via_std_t(tokens_t const &input, permute_t &output) : input(input), output(output) {}
    call_result_t operator()() const {
        std::iota(output.begin(), output.end(), 0);
        std::sort(output.begin(), output.end(), [&](sz_size_t i, sz_size_t j) { return input[i] < input[j]; });

        // Prepare stats and hash the permutation to compare with the reference.
        std::size_t ops_performed = input.size() * std::log2(input.size());
        check_value_t checksum = is_sorting_permutation(input, output);
        std::size_t bytes_passed = accumulate_lengths(input);
        return {bytes_passed, checksum, ops_performed};
    }
};

#if STRINGZILLA_HAS_QSORT_R_ || STRINGZILLA_HAS_QSORT_S_

struct argsort_strings_via_qsort_t {
    tokens_t const &input;
    permute_t &output;

    argsort_strings_via_qsort_t(tokens_t const &input, permute_t &output) : input(input), output(output) {}
    call_result_t operator()() const {
        std::iota(output.begin(), output.end(), 0);
        void *const context = const_cast<tokens_t *>(&input);
#if STRINGZILLA_HAS_QSORT_R_
        qsort_r(output.data(), input.size(), sizeof(sz_size_t), _get_qsort_order, context);
#elif STRINGZILLA_HAS_QSORT_S_
        qsort_s(output.data(), input.size(), sizeof(sz_size_t), _get_qsort_order, context);
#endif

        // Prepare stats and hash the permutation to compare with the reference.
        std::size_t ops_performed = input.size() * std::log2(input.size());
        check_value_t checksum = is_sorting_permutation(input, output);
        std::size_t bytes_passed = accumulate_lengths(input);
        return {bytes_passed, checksum, ops_performed};
    }
};

#endif

/**
 *  @brief Find the array permutation that sorts the input strings.
 *  @warning Some algorithms use more memory than others; this benchmark does not account for it.
 */
void bench_sort_strings(environment_t const &env, corpus_t const &corpus) {
    permute_t permute_buffer(corpus.tokens.size());

    auto base_call = argsort_strings_via_sz<cpu_best<sz_sort_order_best>> {corpus.tokens, permute_buffer};
    std::optional<row_t> const base = bench_nullary(env, corpus, "sz_sort_order_best", base_call);
    print(base);

    // Include STL functionality
    auto std_call = argsort_strings_via_std_t {corpus.tokens, permute_buffer};
    print(bench_nullary(env, corpus, "sort_order<std::sort>", base_call, std_call), baseline_of(base));

    // Include POSIX and WinAPI functionality
#if STRINGZILLA_HAS_QSORT_R_ || STRINGZILLA_HAS_QSORT_S_
    auto qsort_call = argsort_strings_via_qsort_t {corpus.tokens, permute_buffer};
    print(bench_nullary(env, corpus, "sort_order<qsort>", base_call, qsort_call), baseline_of(base));
#endif
}

struct argsort_ci_strings_via_std_t {
    tokens_t const &input;
    std::vector<std::string> const &folded;
    permute_t &output;

    argsort_ci_strings_via_std_t(tokens_t const &input, std::vector<std::string> const &folded, permute_t &output)
        : input(input), folded(folded), output(output) {}
    call_result_t operator()() const {
        std::iota(output.begin(), output.end(), 0);
        std::stable_sort(output.begin(), output.end(), [&](sz_size_t i, sz_size_t j) { return folded[i] < folded[j]; });

        std::size_t ops_performed = input.size() * std::log2(input.size());
        check_value_t checksum = is_uncased_sorting_permutation(folded, output);
        std::size_t bytes_passed = accumulate_lengths(input);
        return {bytes_passed, checksum, ops_performed};
    }
};

/**
 *  @brief Find the array permutation that sorts the input strings in UTF-8 case-folded order.
 *  @warning Some algorithms use more memory than others; this benchmark does not account for it.
 */
void bench_sort_strings_uncased(environment_t const &env, corpus_t const &corpus) {
    permute_t permute_buffer(corpus.tokens.size());
    std::vector<std::string> const folded = fold_tokens(corpus.tokens);

    auto base_call = argsort_ci_strings_via_sz<cpu_best<sz_sort_uncased_order_best>> {corpus.tokens, folded,
                                                                                      permute_buffer};
    std::optional<row_t> const base = bench_nullary(env, corpus, "sz_sort_uncased_order_best", base_call);
    print(base);

    // Include STL functionality, as the case-folded reference
    auto std_call = argsort_ci_strings_via_std_t {corpus.tokens, folded, permute_buffer};
    print(bench_nullary(env, corpus, "sort_uncased_order<std::stable_sort>", base_call, std_call), baseline_of(base));
}

#pragma endregion

#pragma region Intersections Benchmarks

/** Uses the STL's @c std::unordered_map to intersect two string collections. */
struct intersect_strings_via_std_t {
    tokens_t const &input_a;
    tokens_t const &input_b;
    permute_t &output_a;
    permute_t &output_b;

    explicit intersect_strings_via_std_t(intersect_inputs_t &inputs)
        : input_a(inputs.tokens_a), input_b(inputs.tokens_b), output_a(inputs.permute_a), output_b(inputs.permute_b) {}

    call_result_t operator()() const {
        auto const &input_small = input_a.size() < input_b.size() ? input_a : input_b;
        auto const &input_large = input_a.size() < input_b.size() ? input_b : input_a;
        auto &output_small = input_a.size() < input_b.size() ? output_a : output_b;
        auto &output_large = input_a.size() < input_b.size() ? output_b : output_a;

        // Construct an unordered map for the smaller input
        std::unordered_map<std::string_view, sz_size_t> map_small;
        for (sz_size_t index_in_small = 0; index_in_small < input_small.size(); ++index_in_small)
            map_small[input_small[index_in_small]] = index_in_small;

        // Iterate through the larger input and find the intersections
        std::size_t intersections = 0;
        for (sz_size_t index_in_large = 0; index_in_large < input_large.size(); ++index_in_large) {
            auto it = map_small.find(input_large[index_in_large]);
            if (it == map_small.end()) continue;
            output_large[intersections] = index_in_large;
            output_small[intersections] = it->second;
            ++intersections;
        }

        // Prepare stats
        check_value_t checksum = static_cast<check_value_t>(intersections);
        std::size_t bytes_passed = accumulate_lengths(input_a) + accumulate_lengths(input_b);
        return {bytes_passed, checksum, input_a.size() + input_b.size()};
    }
};

/**
 *  @brief Intersect every distinct token with a sample of half as many.
 *  @warning Some algorithms use more memory than others; this benchmark does not account for it.
 */
void bench_intersections(environment_t const &env, corpus_t const &corpus) {
    intersect_inputs_t inputs(corpus, env.settings.seed);

    auto base_call = intersect_strings_via_sz<cpu_best<sz_intersect_best>> {inputs};
    std::optional<row_t> const base = bench_nullary(env, corpus, "sz_intersect_best", base_call);
    print(base);

    // Include STL functionality
    auto std_call = intersect_strings_via_std_t {inputs};
    print(bench_nullary(env, corpus, "intersect<std::unordered_map>", base_call, std_call), baseline_of(base));
}

#pragma endregion

void bench_sort(environment_t &env) {
    corpus_t const &corpus = env.corpora.words();
    fmt::println("Starting sort benchmarks...");
    bench_sort_strings(env, corpus);
    bench_sort_strings_uncased(env, corpus);
    bench_intersections(env, corpus);
}

} // namespace ashvardanian::stringzilla::bench
