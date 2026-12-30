/**
 *  @file cpp/test.cpp
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief The smoke test of the C++ SDK: an @c sz::string built and grown past its inline buffer,
 *      a find and an rfind, a seeded hash, a sort, an intersect, an escape into a caller tape and
 *      an owned one, one round through each batch engine, and what the SDK refuses to compile.
 *
 *  It links the archive a @c stringzilla::cpp consumer links, not the header-only engine, so every
 *  call dispatches through the compiled kernels. The suites in @c test/ check each kernel and each
 *  dispatch point; this one only checks that the public entry points are wired.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint64_t`, `std::uint8_t`
#include <cstdio>  // `std::printf`, `std::fprintf`

#include <algorithm>       // `std::equal` - the two sketches
#include <source_location> // `std::source_location` - where a check failed
#include <string>          // `std::string` - the owning temporary the ranges refuse
#include <string_view>     // `std::string_view` - the borrowed view the ranges accept
#include <type_traits>     // `std::is_convertible_v`
#include <vector>          // `std::vector` - the sort input

#include "stringzilla/stringzilla.h"   // `sz_version_major`, the C ABI the banner reports
#include "stringzilla/stringzilla.hpp" // `sz::string`, `sz::sort_order`, `sz::intersect`, the engines

namespace sz = ashvardanian::stringzilla;

#pragma region Run

/** The run in progress, the one mutable global: the checks that failed in any case. */
struct test_run_t {
    std::size_t failed_checks = 0;
};

inline test_run_t test_run;

/** Holds when @p is_satisfied does; otherwise counts a failed check at the caller's line. */
inline bool expect_true(bool is_satisfied, std::source_location where = std::source_location::current()) noexcept {
    if (is_satisfied) return true;
    std::fprintf(stderr, "  check failed at %s:%u\n", where.file_name(), static_cast<unsigned>(where.line()));
    ++test_run.failed_checks;
    return false;
}

/** Runs one case and prints whether its checks held. */
inline void run_test_case(char const *label, void (*case_function)() noexcept) noexcept {
    std::size_t const failed_before = test_run.failed_checks;
    case_function();
    if (test_run.failed_checks == failed_before) std::printf("- %s ... ok\n", label);
    else std::fprintf(stderr, "- %s ... FAILED\n", label);
}

#pragma endregion Run

#pragma region Compile Time Refusals

/** Whether @p string_type_ answers a member @c find, as STL strings do and StringZilla containers
 *  refuse, naming @c sz::find instead. */
template <typename string_type_>
concept a_string_with_member_find = requires(string_type_ const &text) { text.find("x"); };

static_assert(a_string_with_member_find<std::string_view>,
              "STL views answer a member find, so the probe tells the two kinds of string apart");
static_assert(!a_string_with_member_find<sz::string_view_t>,
              "StringZilla views refuse a member find, so callers reach for sz::find");
static_assert(!a_string_with_member_find<sz::string_t>,
              "StringZilla strings refuse a member find, so callers reach for sz::find");

/** Whether a lazy split accepts @p haystack_type_ as its argument's type, which an owning temporary
 *  fails, as it would die before the range is walked. */
template <typename haystack_type_>
concept a_splittable_haystack = requires(haystack_type_ &&haystack) {
    sz::split(static_cast<haystack_type_ &&>(haystack), " ");
};

static_assert(a_splittable_haystack<sz::string_view_t>, "A lazy split walks a borrowed view in place");
static_assert(a_splittable_haystack<std::string_view>, "A lazy split walks an STL view in place");
static_assert(a_splittable_haystack<sz::string_t &>,
              "A lazy split walks a referenced string, which outlives the range");
static_assert(a_splittable_haystack<std::string &>,
              "A lazy split walks a referenced STL string, which outlives the range");
static_assert(!a_splittable_haystack<std::string>,
              "A lazy split refuses an STL temporary, which would die before the walk");
static_assert(!a_splittable_haystack<sz::string_t>,
              "A lazy split refuses a string temporary, which would die before the walk");

/** Whether the host indexes, iterates or assigns into @p vector_type_, or assigns from
 *  @p source_type_, which device storage refuses. */
template <typename vector_type_>
concept a_host_indexed_vector = requires(vector_type_ &vector) { vector[0]; };
template <typename vector_type_>
concept a_host_iterated_vector = requires(vector_type_ &vector) { vector.begin(), vector.end(); };
template <typename vector_type_>
concept a_host_assigned_vector = requires(
    vector_type_ &vector, std::span<typename vector_type_::value_type const> source) { vector.assign(source); };
template <typename vector_type_, typename source_type_>
concept a_host_assigned_from = requires(vector_type_ &vector, source_type_ const &source) { vector.assign(source); };

/** How many of the columns and verbs the host fills take their memory from @p allocator_type_. */
template <typename allocator_type_>
consteval int host_verbs_taking() {
    sz::strings_view_t const *column = nullptr;
    std::vector<std::string> const *texts = nullptr;
    std::string const &(*extract)(std::string const &) = nullptr;
    std::span<sz_size_t> const order {};
    sz::sort_direction_t const direction = sz::sort_direction_t::ascending_k;
    allocator_type_ const *allocator = nullptr;
    int taking = 0;
    taking += requires { typename sz::strings<allocator_type_>; };
    taking += requires { sz::strings_to_tape(*column, *allocator); };
    taking += requires { sz::strings_join(*column, ",", *allocator); };
    taking += requires { sz::sort_order(*texts, 0, direction, *allocator); };
    taking += requires { sz::sort_order(*texts, extract, order, 0, direction, *allocator); };
    taking += requires { sz::sort_uncased_order(*texts, 0, direction, *allocator); };
    taking += requires { sz::sort_uncased_order(*texts, extract, order, 0, direction, *allocator); };
    taking += requires { sz::intersect(*texts, *texts, 0, *allocator); };
    taking += requires { sz::intersect(*texts, extract, *texts, extract, 0, order, order, *allocator); };
    return taking;
}

/** Bytes in memory only a device touches. */
using device_bytes_t = sz::vector<sz::byte_t, sz::cuda_device_allocator_t>;

static_assert(host_verbs_taking<sz::cuda_pinned_allocator<char>>() == 9 &&
                  host_verbs_taking<sz::policy_allocator<char>>() == 9 &&
                  host_verbs_taking<sz::cuda_device_allocator<char>>() == 0,
              "The host fills columns and scratch in pinned pages and any C policy, never in device memory");
static_assert(std::is_same_v<std::allocator_traits<sz::cuda_pinned_allocator<char>>::rebind_alloc<int>,
                             sz::cuda_pinned_allocator<int>> &&
                  std::is_same_v<std::allocator_traits<sz::cuda_device_allocator<char>>::rebind_alloc<int>,
                                 sz::cuda_device_allocator<int>>,
              "A container rebinding an allocator stays in the same memory of its vendor");
template <typename allocator_type_>
concept a_nullable_allocator = requires(allocator_type_ allocator) {
    { allocator.allocate(1) } noexcept;
};
static_assert(a_nullable_allocator<sz::heap_allocator<int>> && a_nullable_allocator<sz::policy_allocator<int>> &&
                  a_nullable_allocator<sz::cuda_pinned_allocator<int>> &&
                  a_nullable_allocator<sz::cuda_device_allocator<int>>,
              "Every allocator answers exhaustion with null, which our containers turn into a status");
static_assert(a_host_indexed_vector<sz::vector<char, sz::cuda_pinned_allocator<char>>> &&
                  a_host_iterated_vector<sz::vector<char, sz::cuda_pinned_allocator<char>>> &&
                  a_host_assigned_vector<sz::vector<char, sz::cuda_pinned_allocator<char>>> &&
                  a_host_assigned_from<sz::vector<char>, sz::vector<char, sz::cuda_pinned_allocator<char>>>,
              "A vector in host-reachable memory indexes, iterates and assigns on the host");
static_assert(!a_host_indexed_vector<device_bytes_t> && !a_host_iterated_vector<device_bytes_t> &&
                  !a_host_iterated_vector<device_bytes_t const> && !a_host_assigned_vector<device_bytes_t> &&
                  !a_host_assigned_from<sz::vector<sz::byte_t>, device_bytes_t> &&
                  !std::is_convertible_v<device_bytes_t &, std::span<sz::byte_t>> &&
                  !std::is_convertible_v<device_bytes_t const &, std::span<sz::byte_t const>>,
              "A vector in device memory refuses host access and implicit host spans");

static_assert(!std::is_convertible_v<void *, sz_stream_t>, "Only a stream passes where a stream belongs");

#pragma endregion Compile Time Refusals

#pragma region Compile Time Views

/** Whether a view built at compile time sizes, indexes, slices and walks backwards. */
consteval bool a_view_reads_at_compile_time() {
    sz::string_view_t const hello = "hello";
    return hello.size() == 5 && hello[1] == 'e' && hello[1, -1] == "ell" && hello[std::size_t {1}, -1] == "ell" &&
           hello.sub(1, -1) == "ell" && hello.sub(std::size_t {9}).empty() && hello.substr(3) == "lo" &&
           *hello.rbegin() == 'o';
}

static_assert(a_view_reads_at_compile_time(), "Views size, index, slice and walk backwards in constant expressions");
static_assert(sz::string_view_t::npos == std::string::npos && sz::string_t::npos == std::string::npos,
              "Both StringZilla types share the STL npos, so not-found checks port from STL code unchanged");
static_assert(sz::string_view_t("ab") < "abc" && sz::string_view_t("abc") < "abd" && sz::string_view_t("\xFF") > "a" &&
                  sz::string_view_t {} == "" && sz::string_view_t {} < "a",
              "Views order as unsigned bytes in constant expressions, matching the std::string order");
static_assert(sz::less_t::operator()("abc", "abd") && sz::equal_to_t::operator()("abc", "abc") &&
                  !sz::equal_to_t::operator()("abc", "ab"),
              "The functors order and match in constant expressions, so compile-time tables can use them");

/** Whether an Apache Arrow column built at compile time reads its strings in place. */
consteval bool a_tape_indexes_at_compile_time() {
    char const bytes[] = "abcde";
    sz::u32_t const offsets[] = {0, 2, 5};
    sz::strings_view_t const column(bytes, offsets, 2);
    return column.size() == 2 && *column.begin() == "ab" && column[1] == "cde";
}

static_assert(a_tape_indexes_at_compile_time(), "An Arrow column reads its strings in place in constant expressions");

#pragma endregion Compile Time Views

/** An @c sz::string starts empty, holds what it is made from, and keeps its prefix as it grows past
 *  the inline buffer onto the heap. */
static void test_string_append() noexcept {
    sz::string_t fresh;
    expect_true(fresh.empty() && fresh.size() == 0 && fresh == "");

    auto [text, status] = sz::string_t::make("hello");
    if (!expect_true(sz::succeeded(status))) return;
    expect_true(text.size() == 5 && text == "hello");

    std::size_t const inline_capacity = text.capacity();
    for (std::size_t round = 0; round != 32; ++round) expect_true(sz::succeeded(text.append(", world")));
    expect_true(text.size() == 5 + 32 * 7);
    expect_true(text.capacity() > inline_capacity && text.capacity() >= text.size());
    expect_true(text.view().substr(0, 12) == "hello, world");
    expect_true(sz::succeeded(text.push_back('!')) && text.view().back() == '!');
}

/** The first and last occurrences in "abracadabra", of substrings and of single characters. */
static void test_string_find() noexcept {
    auto [text, status] = sz::string_t::make("abracadabra");
    if (!expect_true(sz::succeeded(status))) return;
    expect_true(sz::find(text, "abra") == 0 && sz::rfind(text, "abra") == 7);
    expect_true(sz::find(text, "cad") == 4 && sz::find(text, "abra", 1) == 7);
    expect_true(sz::find_byte(text, 'c') == 4 && sz::rfind_byte(text, 'a') == 10);
    expect_true(sz::find(text, "xyz") == sz::string_t::npos && sz::rfind(text, "xyz") == sz::string_t::npos);
    expect_true(sz::count(sz::string_view_t(), "") == 1);
    std::size_t split_bytes = 0;
    for (sz::string_view_t const part : sz::split("ab cd", " ")) split_bytes += part.size();
    expect_true(split_bytes == 4);
}

/** The SDK hash depends on the seed and is the same for equal bytes wherever they live. */
static void test_string_hash() noexcept {
    sz::string_view_t const view = "The quick brown fox jumps over the lazy dog";
    auto [text, status] = sz::string_t::make(view);
    if (!expect_true(sz::succeeded(status))) return;

    std::size_t const expected_size_hash = static_cast<std::size_t>(sz::hash(view));
    expect_true(sz::hash(text) == sz::hash(view) && sz::hash_t::operator()(view) == expected_size_hash &&
                std::hash<sz::string_view_t>::operator()(view) == expected_size_hash &&
                std::hash<sz::string_t>::operator()(text) == expected_size_hash);
    expect_true(sz::hash(view, 0) != sz::hash(view, 42));

    std::uint64_t const seeds[2] {0, 42};
    std::uint64_t hashes[2] {};
    expect_true(sz::succeeded(sz::hash_multiseed(view, seeds, hashes)));
    expect_true(hashes[0] == sz::hash(view, 0) && hashes[1] == sz::hash(view, 42));
    expect_true(sz::hash_multiseed(view, seeds, {hashes, 1}) == sz::status_t::unexpected_dimensions_k);
}

/** The permutation that sorts four words, two of them equal. */
static void test_sort_order() noexcept {
    std::vector<sz::string_view_t> const words {"banana", "apple", "cherry", "apple"};
    auto [order, status] = sz::sort_order(words);
    if (!expect_true(sz::succeeded(status) && order.size() == words.size())) return;
    expect_true(order[0] == 1 && order[1] == 3);
    expect_true(order[2] == 0 && order[3] == 2);

    auto [descending, descending_status] = sz::sort_order(words, 0, sz::sort_direction_t::descending_k);
    if (!expect_true(sz::succeeded(descending_status) && descending.size() == words.size())) return;
    expect_true(descending[0] == 2 && descending[1] == 0);
}

/** The positions of the two words both lists hold, whatever order the hash table finds them in. */
static void test_intersect() noexcept {
    std::vector<sz::string_view_t> const first {"apple", "banana", "cherry"};
    std::vector<sz::string_view_t> const second {"cherry", "durian", "apple", "elderberry"};
    auto [offsets, status] = sz::intersect(first, second, 42);
    if (!expect_true(sz::succeeded(status) && offsets.first_offsets.size() == 2)) return;
    for (std::size_t match = 0; match != 2; ++match)
        expect_true(first[offsets.first_offsets[match]] == second[offsets.second_offsets[match]]);
}

/** Two queries against two candidates into a block with a padded row, a block one entry short, a
 *  workspace one byte short, and a tight block. */
static void test_levenshtein_engine() noexcept {
    sz::string_view_t const queries[] {"kitten", "flaw"}, candidates[] {"sitting", "lawn"};
    auto [engine, status] = sz::levenshtein_engine_t::make(sz::strings_view_t(queries), sz_levenshtein_bytes_k);
    if (!expect_true(sz::succeeded(status) && engine.queries_count() == 2)) return;
    auto const [needed, sized] = engine.distances_workspace(2, 11);
    if (!expect_true(sz::succeeded(sized) && needed.device.smallest_bytes <= needed.device.fastest_bytes)) return;
    std::size_t const workspace_bytes = needed.device.fastest_bytes;
    sz::vector<sz::byte_t> storage;
    if (!expect_true(sz::succeeded(storage.resize_uninitialized(workspace_bytes)))) return;
    std::span<sz::byte_t> const workspace {storage.data(), workspace_bytes};
    std::size_t distances[5] {};
    expect_true(sz::succeeded(engine.distances(sz::strings_view_t(candidates), {}, {}, SIZE_MAX, distances,
                                               3 * sizeof(std::size_t), workspace)));
    expect_true(distances[0] == 3 && distances[1] == 5 && distances[3] == 7 && distances[4] == 2);
    expect_true(engine.distances(sz::strings_view_t(candidates), {}, {}, SIZE_MAX, {distances, 4},
                                 3 * sizeof(std::size_t), workspace) == sz::status_t::unexpected_dimensions_k);
    expect_true(engine.distances(sz::strings_view_t(candidates), {}, {}, SIZE_MAX, distances, 3 * sizeof(std::size_t),
                                 {workspace.data(), workspace_bytes - 1}) == sz::status_t::unexpected_dimensions_k);

    std::size_t tight_distances[4] {};
    expect_true(sz::succeeded(engine.distances(sz::strings_view_t(candidates), {}, {}, SIZE_MAX, tight_distances,
                                               2 * sizeof(std::size_t), workspace)));
    expect_true(tight_distances[0] == 3 && tight_distances[1] == 5 && tight_distances[2] == 7 &&
                tight_distances[3] == 2);

    std::size_t const symbol_counts[] {7, 4}, order[] {1, 0}, past[] {2, 0};
    std::size_t hinted[4] {};
    expect_true(sz::succeeded(engine.distances(sz::strings_view_t(candidates), symbol_counts, order, SIZE_MAX, hinted,
                                               2 * sizeof(std::size_t), workspace)));
    expect_true(std::equal(hinted, hinted + 4, tight_distances));
    expect_true(engine.distances(sz::strings_view_t(candidates), {symbol_counts, 1}, {}, SIZE_MAX, hinted,
                                 2 * sizeof(std::size_t), workspace) == sz::status_t::unexpected_dimensions_k);
    expect_true(engine.distances(sz::strings_view_t(candidates), {}, past, SIZE_MAX, hinted, 2 * sizeof(std::size_t),
                                 workspace) == sz::status_t::unexpected_dimensions_k);
}

/** The share of a query's bigrams each candidate holds, and equal sketches of equal texts. */
static void test_ngrams_engine() noexcept {
    sz::string_view_t const queries[] {"abcd"}, candidates[] {"xabcdx", "zzz"};
    std::size_t const widths[] {2};
    auto [engine, status] = sz::ngrams_engine_t::make(sz::strings_view_t(queries), widths, 0);
    if (!expect_true(sz::succeeded(status) && engine.queries_count() == 1 && engine.widths_count() == 1)) return;
    auto const [overlaps_needed, overlaps_sized] = engine.overlaps_workspace(2, 9);
    if (!expect_true(sz::succeeded(overlaps_sized) &&
                     overlaps_needed.device.smallest_bytes <= overlaps_needed.device.fastest_bytes))
        return;
    std::size_t const overlaps_bytes = overlaps_needed.device.fastest_bytes;
    sz::vector<sz::byte_t> overlaps_storage;
    if (!expect_true(sz::succeeded(overlaps_storage.resize_uninitialized(overlaps_bytes)))) return;
    std::span<sz::byte_t> const overlaps_workspace {overlaps_storage.data(), overlaps_bytes};
    float shares[2] {-1.0f, -1.0f};
    expect_true(sz::succeeded(engine.overlaps(sz::strings_view_t(candidates), 1.0f, shares, 2 * sizeof(float),
                                              sizeof(float), overlaps_workspace)));
    expect_true(shares[0] == 1.0f && shares[1] == 0.0f);
    expect_true(engine.overlaps(sz::strings_view_t(candidates), 1.0f, {shares, 1}, 2 * sizeof(float), sizeof(float),
                                overlaps_workspace) == sz::status_t::unexpected_dimensions_k);

    sz::string_view_t const texts[] {"the same text", "the same text"};
    auto const [sketches_needed, sketches_sized] = engine.sketches_workspace(2, 26, 8);
    if (!expect_true(sz::succeeded(sketches_sized) &&
                     sketches_needed.device.smallest_bytes <= sketches_needed.device.fastest_bytes))
        return;
    std::size_t const sketches_bytes = sketches_needed.device.fastest_bytes;
    sz::vector<sz::byte_t> sketches_storage;
    if (!expect_true(sz::succeeded(sketches_storage.resize_uninitialized(sketches_bytes)))) return;
    std::span<sz::byte_t> const sketches_workspace {sketches_storage.data(), sketches_bytes};
    std::uint8_t sketches[16] {};
    expect_true(sz::succeeded(engine.sketches(sz::strings_view_t(texts), 8, sketches, 8, sketches_workspace)));
    expect_true(std::equal(sketches, sketches + 8, sketches + 8));
    expect_true(engine.sketches(sz::strings_view_t(texts), 8, {sketches, 15}, 8, sketches_workspace) ==
                sz::status_t::unexpected_dimensions_k);
}

/** Overlapping "he" and "she" in "ushers" and nothing in "none", marked, counted and found. */
static void test_substrings_engine() noexcept {
    sz::string_view_t const needles[] {"he", "she"}, haystacks[] {"ushers", "none"};
    auto [engine, status] = sz::substrings_engine_t::make(sz::strings_view_t(needles), sz_cased_k,
                                                          sz_substrings_overlapping_k,
                                                          STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0);
    if (!expect_true(sz::succeeded(status) && engine.needles_count() == 2)) return;
    auto const [needed, sized] = engine.workspace(2, 10);
    if (!expect_true(sz::succeeded(sized) && needed.device.smallest_bytes <= needed.device.fastest_bytes)) return;
    std::size_t const workspace_bytes = needed.device.fastest_bytes;
    sz::vector<sz::byte_t> storage;
    if (!expect_true(sz::succeeded(storage.resize_uninitialized(workspace_bytes)))) return;
    std::span<sz::byte_t> const workspace {storage.data(), workspace_bytes};
    sz_u1x8_t contained[1] {};
    expect_true(sz::succeeded(engine.contains(sz::strings_view_t(haystacks), contained, workspace)) &&
                contained[0] == 1);
    std::size_t counts[2] {}, overflow = 1;
    expect_true(
        sz::succeeded(engine.counts(sz::strings_view_t(haystacks), counts, sizeof(std::size_t), overflow, workspace)));
    expect_true(counts[0] == 2 && counts[1] == 0 && overflow == 0);
    sz_match_t matches[2] {};
    std::size_t offsets[3] {};
    expect_true(sz::succeeded(engine.search(sz::strings_view_t(haystacks), matches, offsets, overflow, workspace)));
    expect_true(offsets[1] == 2 && offsets[2] == 2 && overflow == 0);
    expect_true(engine.search(sz::strings_view_t(haystacks), matches, {offsets, 2}, overflow, workspace) ==
                sz::status_t::unexpected_dimensions_k);
    expect_true(engine.search(sz::strings_view_t(haystacks), matches, offsets, overflow,
                              {workspace.data(), workspace_bytes - 1}) == sz::status_t::unexpected_dimensions_k);
}

/** One JSON path counted in a document holding it and in one without, then in a malformed one. */
static void test_subdocuments_engine() noexcept {
    sz::string_view_t const paths[] {"$.a"}, documents[] {R"({"a": 1})", R"({"b": 2})"}, broken[] {"{}", "{"};
    std::size_t malformed_index = 0;
    auto [engine, status] = sz::subdocuments_engine_t::make(sz::strings_view_t(paths), sz_subdocuments_json_k,
                                                            sz_subdocuments_options_none_k, malformed_index);
    if (!expect_true(sz::succeeded(status) && engine.paths_count() == 1)) return;
    auto const [needed, sized] = engine.workspace(2, 16);
    if (!expect_true(sz::succeeded(sized) && needed.device.smallest_bytes <= needed.device.fastest_bytes)) return;
    std::size_t const workspace_bytes = needed.device.fastest_bytes;
    sz::vector<sz::byte_t> storage;
    if (!expect_true(sz::succeeded(storage.resize_uninitialized(workspace_bytes)))) return;
    std::span<sz::byte_t> const workspace {storage.data(), workspace_bytes};
    std::size_t counts[2] {}, overflow = 1;
    expect_true(sz::succeeded(engine.counts(sz::strings_view_t(documents), counts, sizeof(std::size_t), malformed_index,
                                            overflow, workspace)));
    expect_true(counts[0] == 1 && counts[1] == 0 && malformed_index == 2 && overflow == 0);
    expect_true(engine.counts(sz::strings_view_t(documents), {counts, 1}, sizeof(std::size_t), malformed_index,
                              overflow, workspace) == sz::status_t::unexpected_dimensions_k);
    expect_true(engine.counts(sz::strings_view_t(broken), counts, sizeof(std::size_t), malformed_index, overflow,
                              workspace) == sz::status_t::invalid_syntax_k &&
                malformed_index == 1);
}

/** Runs of digits counted and rewritten, and a malformed pattern named by its index. */
static void test_regex_engine() noexcept {
    sz::string_view_t const patterns[] {"[0-9]+"}, haystacks[] {"a1b22", "none"}, replacements[] {"#"};
    std::size_t malformed_index = 0;
    auto [engine, status] = sz::regex_engine_t::make(sz::strings_view_t(patterns), sz_cased_k, malformed_index);
    if (!expect_true(sz::succeeded(status) && engine.patterns_count() == 1)) return;
    auto const [needed, sized] = engine.workspace(2, 9);
    if (!expect_true(sz::succeeded(sized) && needed.device.smallest_bytes <= needed.device.fastest_bytes)) return;
    std::size_t const workspace_bytes = needed.device.fastest_bytes;
    sz::vector<sz::byte_t> storage;
    if (!expect_true(sz::succeeded(storage.resize_uninitialized(workspace_bytes)))) return;
    std::span<sz::byte_t> const workspace {storage.data(), workspace_bytes};
    std::size_t counts[2] {}, overflow = 1;
    expect_true(
        sz::succeeded(engine.counts(sz::strings_view_t(haystacks), counts, sizeof(std::size_t), overflow, workspace)));
    expect_true(counts[0] == 2 && counts[1] == 0 && overflow == 0);
    char target[16] {};
    std::size_t offsets[3] {};
    expect_true(sz::succeeded(engine.replace(sz::strings_view_t(haystacks), sz::strings_view_t(replacements), target,
                                             offsets, overflow, workspace)));
    expect_true(offsets[2] == 8 && sz::string_view_t(target, offsets[2]) == "a#b#none");
    expect_true(engine.counts(sz::strings_view_t(haystacks), counts, sizeof(std::size_t), overflow,
                              {workspace.data(), workspace_bytes - 1}) == sz::status_t::unexpected_dimensions_k);

    sz::string_view_t const broken[] {"ok", "(unclosed"};
    auto [refused, refused_status] = sz::regex_engine_t::make(sz::strings_view_t(broken), sz_cased_k, malformed_index);
    expect_true(refused_status == sz::status_t::invalid_syntax_k && malformed_index == 1);
}

/** JSON escapes into a caller tape at the sized, the exact and a short payload, then owned; the
 *  last offset always names the bytes the whole output needs. */
static void test_strings_escape() noexcept {
    sz::string_view_t const texts[] {"a\"b", "cd"};
    sz::strings_view_t const strings(texts);
    std::size_t payload_capacity = 0;
    auto const [needed, sized] = sz::strings_escape_workspace(2, 5, sz_escape_json_k, payload_capacity);
    if (!expect_true(sz::succeeded(sized) && needed.device.fastest_bytes == 0 && payload_capacity == 30)) return;
    char payload[30] {};
    sz_u32_t offsets[3] {};
    sz_strings_span_t tape {};
    tape.layout = sz_strings_u32_tape_k, tape.count = 2, tape.payload_bytes = payload_capacity;
    tape.data.u32_tape.data = payload, tape.data.u32_tape.offsets = offsets;
    expect_true(sz::succeeded(sz::strings_escape(strings, sz_escape_json_k, tape, {})) && offsets[2] == 6 &&
                sz::string_view_t(payload, 6) == "a\\\"bcd");
    tape.payload_bytes = 6;
    expect_true(sz::succeeded(sz::strings_escape(strings, sz_escape_json_k, tape, {})) && offsets[2] == 6);
    // Short, the offsets still name every string, so the last one asks for 6 bytes.
    tape.payload_bytes = 3;
    expect_true(sz::succeeded(sz::strings_escape(strings, sz_escape_json_k, tape, {})) && offsets[1] == 4 &&
                offsets[2] == 6);

    auto const [escaped, escaped_status] = sz::strings_escape(strings, sz_escape_json_k);
    expect_true(sz::succeeded(escaped_status) && escaped.size() == 2 && escaped[0] == "a\\\"b" && escaped[1] == "cd");

    // Columns of no payload bytes, one of no strings at all included, need no payload block.
    sz::string_view_t const empty_texts[] {""};
    auto const [empty, empty_status] = sz::strings_escape(sz::strings_view_t(empty_texts), sz_escape_json_k);
    expect_true(sz::succeeded(empty_status) && empty.size() == 1 && empty[0].empty());
    auto const [none, none_status] = sz::strings_escape(sz::strings_t {}.view(), sz_escape_hex_k);
    expect_true(sz::succeeded(none_status) && none.empty());
}

int main() {
    std::printf("StringZilla %d.%d.%d through the C++ SDK\n", sz_version_major(), sz_version_minor(),
                sz_version_patch());
    run_test_case("sz::string::append", test_string_append);
    run_test_case("sz::string::find", test_string_find);
    run_test_case("sz::string_view_t::hash", test_string_hash);
    run_test_case("sz::sort_order", test_sort_order);
    run_test_case("sz::intersect", test_intersect);
    run_test_case("sz::strings_escape", test_strings_escape);
    run_test_case("sz::levenshtein_engine_t", test_levenshtein_engine);
    run_test_case("sz::ngrams_engine_t", test_ngrams_engine);
    run_test_case("sz::substrings_engine_t", test_substrings_engine);
    run_test_case("sz::subdocuments_engine_t", test_subdocuments_engine);
    run_test_case("sz::regex_engine_t", test_regex_engine);

    if (test_run.failed_checks != 0) {
        std::fprintf(stderr, "%zu check(s) failed\n", test_run.failed_checks);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
