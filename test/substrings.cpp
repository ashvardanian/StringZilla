/**
 *  @file test/substrings.cpp
 *  @author Ash Vardanian
 *  @date August 8, 2026
 *  @brief Multi-pattern search tests: known answers, a brute-force oracle, and the dispatched verbs
 *      checked against it.
 *
 *  The oracle in `cross.hpp` is a naive scan of every needle at every offset, which is what an
 *  Aho-Corasick automaton has to agree with by construction. Under case folding it folds both sides
 *  with the library's own @c sz_utf8_uncased_fold and searches the folded haystack, then snaps the
 *  span it found back onto whole source codepoints, testing the automaton rather than the fold.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(STRINGZILLA_DEBUG)
#undef STRINGZILLA_DEBUG
#endif
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

#include "stringzilla/stringzilla.h"       // `sz_substrings_engine_init`, `sz_substrings_bm25_scores`
#include "stringzilla/substrings/simt.cuh" // `sz_substrings_chunk_bytes_simt_`

#include <cstdlib> // `std::malloc`, `std::free`

#include <algorithm> // `std::sort`
#include <limits>    // `std::numeric_limits`
#include <string>    // `std::string`
#include <vector>    // `std::vector`

#include "cross.hpp"   // `substrings_tier_t`, `check_substrings_unit_`, `check_substrings_equivalence_`
#include "harness.hpp" // `random_string`, `refusing_c_allocator`, `case_stream_key`, `expect_true`

namespace ashvardanian::stringzilla::test {

#pragma region Helpers

/** The dispatched engine builder over the CPU capabilities, in the shape of its capability kernels,
 *  whose mask sits before the allocator. */
static sz_status_t substrings_engine_init_dispatched_(sz_substrings_engine_t *engine, sz_strings_view_t const *needles,
                                                      sz_case_sensitivity_t case_sensitivity,
                                                      sz_substrings_overlap_policy_t overlap_policy,
                                                      sz_size_t hot_states, sz_size_t matches_budget,
                                                      sz_size_t haystacks_budget, sz_allocator_t *allocator,
                                                      sz_stream_t stream) {
    return sz_substrings_engine_init(engine, needles, case_sensitivity, overlap_policy, hot_states, matches_budget,
                                     haystacks_budget, allocator, sz_cap_cpus_k, stream);
}

/** The dispatched builder and the verbs that walk whatever capability it prepared for. */
static substrings_tier_t const substrings_dispatched {
    substrings_engine_init_dispatched_, sz_substrings_counts,   sz_substrings_search, sz_substrings_replace,
    sz_substrings_bm25_scores,          sz_substrings_workspace};

/** Compiles @p needles, so a refusal can be asserted on without naming a collection of its own. */
static sz_status_t build_over_(std::vector<std::string> const &needles, sz_case_sensitivity_t sensitivity,
                               sz_allocator_t *allocator, sz_substrings_engine_t *engine) {
    std::vector<sz_string_view_t> views;
    sz_strings_view_t const needle_strings = strings_over_(needles, views);
    return sz_substrings_engine_init(engine, &needle_strings, sensitivity, sz_substrings_overlapping_k,
                                     STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0, allocator, sz_cap_cpus_k, nullptr);
}

/** An allocator granting its first @c grants requests and refusing the rest, tallying the
 *  bytes it holds. */
struct rationed_allocator_t {

    /** Requests still to be granted before every later one is refused. */
    std::size_t grants {};

    /** Bytes handed out and not yet returned. */
    std::size_t bytes_held {};

    /** The C-side view, whose handle points back at this object. */
    sz_allocator_t allocator {};

    explicit rationed_allocator_t(std::size_t granted) noexcept : grants(granted) {
        allocator.allocate = +[](sz_size_t length, void *handle, sz_stream_t) -> void * {
            rationed_allocator_t &self = *static_cast<rationed_allocator_t *>(handle);
            if (!self.grants) return nullptr;
            void *const pointer = std::malloc(length ? length : 1);
            if (pointer) --self.grants, self.bytes_held += length;
            return pointer;
        };
        allocator.free = +[](void *pointer, sz_size_t length, void *handle, sz_stream_t) {
            static_cast<rationed_allocator_t *>(handle)->bytes_held -= length;
            std::free(pointer);
        };
        allocator.handle = this;
    }
    rationed_allocator_t(rationed_allocator_t const &) = delete;
    rationed_allocator_t &operator=(rationed_allocator_t const &) = delete;
};

/** Refuses the build's allocations one later each round, so every error path proves it frees
 *  what it took. */
static void check_build_refusals_(std::vector<std::string> const &needles, sz_case_sensitivity_t sensitivity) {
    for (std::size_t granted = 0;; ++granted) {
        rationed_allocator_t rationed(granted);
        sz_substrings_engine_t engine {};
        sz_status_t const status = build_over_(needles, sensitivity, &rationed.allocator, &engine);
        if (status == sz_success_k) {
            sz_substrings_engine_free(&engine, nullptr);
            expect_equal(rationed.bytes_held, 0);
            return;
        }
        expect_equal(status, sz_bad_alloc_k);
        expect_equal(engine.tables.host, nullptr, "A refused build leaves the engine untouched");
        expect_equal(rationed.bytes_held, 0, "A refused build returns everything it took");
    }
}

/** An uncased match spans the fewest whole letters, a rewrite takes only the letters matched whole,
 *  and a malformed byte equals only itself. */
static void check_uncased_spans_() {
    struct {
        std::string haystack, needle;
        expected_matches_t matches;
        std::string rewritten;
    } const rows[] {
        {"sßx", "ss", {{0, 0, 1, 2}}, "s*x"},
        {"ßs", "ss", {{0, 0, 0, 2}}, "*s"},
        {"ß", "s", {{0, 0, 0, 2}}, "*"},
        {"ßß", "sss", {{0, 0, 0, 4}}, "ßß"},
        {"ﬆ", "t", {{0, 0, 0, 3}}, "ﬆ"},
        {"ﬃ", "f", {{0, 0, 0, 3}}, "ﬃ"},
        {"CAF\xE9", "caf\xE9", {{0, 0, 0, 4}}, "*"},
        {"é", "\xC3", {}, "é"},
    };
    for (auto const &row : rows) {
        std::vector<std::string> const haystacks {row.haystack}, needles {row.needle}, replacements {"*"};
        std::vector<sz_string_view_t> haystack_views, needle_views, replacement_views;
        sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
        sz_strings_view_t const needle_strings = strings_over_(needles, needle_views);
        sz_strings_view_t const replacement_strings = strings_over_(replacements, replacement_views);
        sz_substrings_engine_t engine;
        expect_equal(
            substrings_dispatched.init(&engine, &needle_strings, sz_uncased_k, sz_substrings_leftmost_longest_k,
                                       STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0, nullptr, nullptr),
            sz_success_k);
        substrings_workspace_t workspace(substrings_dispatched.workspace, engine, haystacks.size());
        expect_true(backend_find_(substrings_dispatched, &engine, &haystack_strings, workspace) == row.matches);
        std::string rewritten(row.haystack.size() + 1, '\0');
        sz_size_t offsets[2] {};
        expect_equal(
            sz_substrings_replace(&engine, &haystack_strings, &replacement_strings, rewritten.data(), rewritten.size(),
                                  offsets, &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
            sz_success_k);
        expect_equal(rewritten.substr(0, offsets[1]), row.rewritten);
        sz_substrings_engine_free(&engine, nullptr);
    }
}

/** The widest chunk a device walks holds the longest match four times over and its share of the
 *  text, and one byte more of either passes the limit its host refuses at. */
static void check_chunk_limit_() {
    sz_size_t const limit = sz_substrings_gpu_chunk_bytes_max_k;
    sz_substrings_engine_t engine {};
    expect_equal(sz_substrings_chunk_bytes_simt_(&engine, 0), 1);
    engine.max_source_match_bytes = static_cast<sz_u32_t>(limit / 4);
    expect_true(sz_substrings_chunk_bytes_simt_(&engine, 0) <= limit);
    ++engine.max_source_match_bytes;
    expect_true(sz_substrings_chunk_bytes_simt_(&engine, 0) > limit);
    engine.max_source_match_bytes = 5, engine.chunk_budget = 3;
    expect_equal(sz_substrings_chunk_bytes_simt_(&engine, 60), 20);
    expect_equal(sz_substrings_chunk_bytes_simt_(&engine, 61), 21);
    engine.chunk_budget = 1;
    expect_equal(sz_substrings_chunk_bytes_simt_(&engine, limit), limit);
    expect_true(sz_substrings_chunk_bytes_simt_(&engine, limit + 1) > limit);
}

#pragma endregion Helpers

#pragma region Unit Cases

/** The textbook cases, where a wrong failure link or a missed output run shows up by name. */
void test_substrings_unit() {
    check_substrings_unit_(substrings_dispatched);

    // Containment marks the haystacks counts finds a match in under every overlap policy, past
    // one block of 64 and into a partial last byte, whose bits past the last haystack stay zero.
    std::vector<std::string> haystacks(70, "plain hay");
    for (std::size_t index = 0; index < haystacks.size(); index += 3) haystacks[index] = "a needle in the hay";
    haystacks[5].clear();
    std::vector<std::string> const needles {"needle", "eedl", "absent"};
    std::vector<sz_string_view_t> needle_views, haystack_views;
    sz_strings_view_t const needle_strings = strings_over_(needles, needle_views);
    sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
    for (sz_substrings_overlap_policy_t const policy :
         {sz_substrings_overlapping_k, sz_substrings_leftmost_longest_k}) {
        sz_substrings_engine_t engine;
        expect_equal(substrings_dispatched.init(&engine, &needle_strings, sz_cased_k, policy,
                                                STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0, nullptr, nullptr),
                     sz_success_k);
        substrings_workspace_t workspace(substrings_dispatched.workspace, engine, haystacks.size());
        std::vector<sz_size_t> counts(haystacks.size());
        std::vector<sz_u1x8_t> contained(sz_size_divide_round_up(haystacks.size(), 8), 0xFF);
        expect_equal(sz_substrings_counts(&engine, &haystack_strings, counts.data(), sizeof(sz_size_t),
                                          &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        expect_equal(sz_substrings_contains(&engine, &haystack_strings, contained.data(), workspace.data(),
                                            workspace.bytes(), nullptr),
                     sz_success_k);
        for (std::size_t index = 0; index != haystacks.size(); ++index)
            expect_equal((contained[index >> 3] >> (index & 7) & 1) != 0, counts[index] != 0);
        expect_equal(contained.back() >> (haystacks.size() & 7), 0);
        sz_substrings_engine_free(&engine, nullptr);
    }

    check_uncased_spans_();
    check_chunk_limit_();
}

/** What the verbs refuse, which is as much of the contract as what they accept. */
void test_substrings_safety() {
    split_mix_generator_t generator {case_stream_key()};
    handle_checked_heap_t heap;
    sz_substrings_engine_t engine;
    std::vector<sz_string_view_t> views;

    // An empty needle would match at every position, so the whole vocabulary is refused rather than shifting
    // every later needle's reported index.
    {
        std::vector<std::string> const empty_needle {"ab", "", "cd"};
        expect_equal(build_over_(empty_needle, sz_cased_k, &heap.allocator, &engine), sz_unexpected_dimensions_k);
    }

    // An empty vocabulary has no automaton to build.
    {
        std::vector<std::string> const no_needles;
        expect_equal(build_over_(no_needles, sz_cased_k, &heap.allocator, &engine), sz_unexpected_dimensions_k);
    }

    std::vector<std::string> const needles {"ab", "cd"};
    std::vector<std::string> const haystacks {"abcd"};
    std::vector<std::string> const replacements {"x", "y"};
    std::vector<sz_string_view_t> haystack_views, replacement_views;
    sz_strings_view_t const needle_strings = strings_over_(needles, views);
    sz_strings_view_t const haystack_strings = strings_over_(haystacks, haystack_views);
    sz_strings_view_t const replacement_strings = strings_over_(replacements, replacement_views);
    expect_equal(sz_substrings_engine_init(&engine, &needle_strings, sz_cased_k, sz_substrings_overlapping_k,
                                           STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0, &heap.allocator, sz_cap_cpus_k,
                                           nullptr),
                 sz_success_k);
    substrings_workspace_t workspace(sz_substrings_workspace, engine, haystacks.size());

    // A capacity that cannot hold the matches is not an error: the last boundary names the total,
    // and a host round has no budget to overflow.
    {
        std::vector<sz_size_t> offsets(haystacks.size() + 1, STRINGZILLA_SIZE_MAX);
        expect_equal(sz_substrings_search(&engine, &haystack_strings, nullptr, 0, offsets.data(), &workspace.overflow,
                                          workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        expect_true(offsets[haystacks.size()] == 2 && workspace.overflow == 0);
    }

    // A null, misaligned or short workspace, or a null overflow word, is refused before any walk.
    {
        std::vector<sz_size_t> offsets(haystacks.size() + 1, STRINGZILLA_SIZE_MAX);
        char *const block = static_cast<char *>(workspace.data());
        for (auto [start, bytes] : {std::pair<char *, sz_size_t> {nullptr, workspace.bytes()},
                                    std::pair<char *, sz_size_t> {block, workspace.bytes() - 1}})
            expect_equal(sz_substrings_search(&engine, &haystack_strings, nullptr, 0, offsets.data(),
                                              &workspace.overflow, start, bytes, nullptr),
                         sz_unexpected_dimensions_k);
        std::vector<sz_u64_t> padded((workspace.bytes() + sz_default_alignment_k) / sizeof(sz_u64_t) + 1);
        sz_size_t const padding = (0 - reinterpret_cast<sz_size_t>(padded.data())) & (sz_default_alignment_k - 1);
        char *const misaligned = reinterpret_cast<char *>(padded.data()) + padding + sizeof(sz_u64_t);
        expect_equal(sz_substrings_search(&engine, &haystack_strings, nullptr, 0, offsets.data(), &workspace.overflow,
                                          misaligned, workspace.bytes(), nullptr),
                     sz_misaligned_k);
        expect_equal(sz_substrings_search(&engine, &haystack_strings, nullptr, 0, offsets.data(), nullptr,
                                          workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(offsets[0], STRINGZILLA_SIZE_MAX);
    }

    // A substitution over matches that share bytes is not a function, so the overlapping policy is refused.
    {
        std::vector<sz_size_t> offsets(haystacks.size() + 1, 0);
        expect_equal(sz_substrings_replace(&engine, &haystack_strings, &replacement_strings, nullptr, 0, offsets.data(),
                                           &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                     sz_status_unknown_k);
    }

    // An output stride of zero cannot address one entry per haystack, whatever the haystack count.
    {
        std::vector<sz_size_t> counts(haystacks.size(), STRINGZILLA_SIZE_MAX);
        sz_substrings_bm25_t const unnormalized {1.2f, 0.0f, 0.0f};
        sz_f32_t const weights[] {1.0f, 2.0f};
        sz_f32_t score = -1;
        expect_equal(sz_substrings_counts(&engine, &haystack_strings, counts.data(), 0, &workspace.overflow,
                                          workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(sz_substrings_bm25_scores(&engine, &haystack_strings, nullptr, &unnormalized, weights, &score, 0,
                                               workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_true(counts[0] == STRINGZILLA_SIZE_MAX && score == -1);
    }

    // BM25 needs a weight per needle, a normalization in [0, 1], and a mean when it normalizes.
    {
        sz_f32_t const weights[] {1.0f, 2.0f};
        sz_f32_t score = -1;
        sz_substrings_bm25_t const meanless {1.2f, 0.75f, 0.0f};
        sz_substrings_bm25_t const unnormalized {1.2f, 0.0f, 0.0f};
        sz_substrings_bm25_t const undefined {1.2f, std::numeric_limits<sz_f32_t>::quiet_NaN(), 1.0f};
        sz_substrings_bm25_t const overnormalized {1.2f, 1.5f, 1.0f};
        expect_equal(sz_substrings_bm25_scores(&engine, &haystack_strings, nullptr, &unnormalized, nullptr, &score,
                                               sizeof(sz_f32_t), workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(sz_substrings_bm25_scores(&engine, &haystack_strings, nullptr, &meanless, weights, &score,
                                               sizeof(sz_f32_t), workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(sz_substrings_bm25_scores(&engine, &haystack_strings, nullptr, &undefined, weights, &score,
                                               sizeof(sz_f32_t), workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(sz_substrings_bm25_scores(&engine, &haystack_strings, nullptr, &overnormalized, weights, &score,
                                               sizeof(sz_f32_t), workspace.data(), workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        expect_equal(score, -1);
        // Without normalization the mean is never read: "ab" and "cd" once each, `tf·(k1+1)/(tf+k1)` = 1.
        expect_equal(sz_substrings_bm25_scores(&engine, &haystack_strings, nullptr, &unnormalized, weights, &score,
                                               sizeof(sz_f32_t), workspace.data(), workspace.bytes(), nullptr),
                     sz_success_k);
        expect_near(score, 3.0f, 1e-6f);
    }

    sz_substrings_engine_free(&engine, nullptr);

    // One replacement per needle, so a shorter list names no substitution for the needles it omits.
    {
        std::vector<std::string> const one_replacement {"x"};
        std::vector<sz_string_view_t> one_views;
        sz_strings_view_t const one_strings = strings_over_(one_replacement, one_views);
        std::vector<sz_size_t> offsets(haystacks.size() + 1, 0);
        sz_substrings_engine_t covering;
        expect_equal(sz_substrings_engine_init(&covering, &needle_strings, sz_cased_k, sz_substrings_leftmost_first_k,
                                               STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0, &heap.allocator,
                                               sz_cap_cpus_k, nullptr),
                     sz_success_k);
        substrings_workspace_t covering_workspace(sz_substrings_workspace, covering, haystacks.size());
        expect_equal(sz_substrings_replace(&covering, &haystack_strings, &one_strings, nullptr, 0, offsets.data(),
                                           &covering_workspace.overflow, covering_workspace.data(),
                                           covering_workspace.bytes(), nullptr),
                     sz_unexpected_dimensions_k);
        // A null workspace is refused before the step to its counters, which follow the ring here.
        sz_substrings_bm25_t const unnormalized {1.2f, 0.0f, 0.0f};
        sz_f32_t const weights[] {1.0f, 2.0f};
        sz_f32_t score = -1;
        expect_equal(sz_substrings_bm25_scores(&covering, &haystack_strings, nullptr, &unnormalized, weights, &score,
                                               sizeof(sz_f32_t), nullptr, 0, nullptr),
                     sz_unexpected_dimensions_k);
        sz_substrings_engine_free(&covering, nullptr);
    }
    expect_equal(heap.live_allocations, 0);

    // A refused allocation is reported as `sz_bad_alloc_k`, and construction is the only verb that allocates.
    {
        sz_allocator_t refusing = refusing_c_allocator();
        sz_substrings_engine_t refused {};
        expect_equal(build_over_(needles, sz_cased_k, &refusing, &refused), sz_bad_alloc_k);
        expect_equal(refused.tables.host, nullptr);
    }

    // Every allocation site of the build refused in turn, past the trie's and the arena's first growth.
    {
        std::vector<std::string> wide;
        for (std::size_t index = 0; index != 600; ++index)
            wide.push_back(random_string(generator, 3 + index % 6, "abcdefghijklmnopqrstuvwxyz"));
        std::sort(wide.begin(), wide.end());
        wide.erase(std::unique(wide.begin(), wide.end()), wide.end());
        check_build_refusals_(wide, sz_cased_k);
        check_build_refusals_(wide, sz_uncased_k);
    }
}

/** Random vocabularies over random corpora through the dispatched verbs, which is what reaches the
 *  packing search's fallbacks. */
void test_substrings_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_substrings_equivalence_(generator, substrings_dispatched);
}

#pragma endregion Unit Cases

} // namespace ashvardanian::stringzilla::test
