/**
 *  @file test/parallel.cpp
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Checks the thread scheduler and the batch verbs it splits.
 *
 *  Every tile runs once at any thread count, on a worker index no other worker holds meanwhile, and
 *  the status of a failing one comes back. Halving tiles cover every item once, a packed verb gives
 *  one thread's rows on many, and a short row stride is refused.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::max_align_t`

#include <atomic> // `std::atomic_ref`
#include <memory> // `std::align`
#include <string> // `std::string`
#include <vector> // `std::vector`

#include "harness.hpp" // `expect_equal`
#include "parallel.h"  // `sz_parallel_for_tiles`, `sz_parallel_regex_search`

namespace ashvardanian::stringzilla::test {

struct scheduler_log_t {
    std::vector<unsigned> runs_per_tile;
    std::vector<unsigned> workers_in_use;
    sz_size_t failing_tile = static_cast<sz_size_t>(-1);
    unsigned misnumbered_workers = 0;
};

sz_status_t record_tile_(sz_size_t tile_index, sz_size_t worker_index, void *context) {
    scheduler_log_t &log = *static_cast<scheduler_log_t *>(context);
    std::atomic_ref<unsigned>(log.runs_per_tile[tile_index]).fetch_add(1, std::memory_order_relaxed);
    if (worker_index >= log.workers_in_use.size() ||
        std::atomic_ref<unsigned>(log.workers_in_use[worker_index]).exchange(1, std::memory_order_relaxed)) {
        std::atomic_ref<unsigned>(log.misnumbered_workers).fetch_add(1, std::memory_order_relaxed);
        return sz_success_k;
    }
    std::atomic_ref<unsigned>(log.workers_in_use[worker_index]).store(0, std::memory_order_relaxed);
    return tile_index == log.failing_tile ? sz_bad_alloc_k : sz_success_k;
}

/** Thread counts to run: 0 for the affinity mask, then up past any core count, so the scheduler
 *  multiplexes them. */
constexpr sz_size_t thread_counts_k[] = {0, 1, 4, 64, 4096};
constexpr sz_size_t tiles_count_k = 10000;

/** Every tile runs exactly once on a worker index below the thread and tile counts that no other
 *  worker holds meanwhile, and the call reports success, at every thread count. Three tiles keep
 *  the larger thread counts above the tile count. */
void test_parallel_every_tile_once() {
    for (sz_size_t tile_count : {tiles_count_k, sz_size_t(3)})
        for (sz_size_t threads : thread_counts_k) {
            scheduler_log_t log;
            log.runs_per_tile.assign(tile_count, 0);
            log.workers_in_use.assign(sz::min_of(threads ? threads : sz_parallel_concurrency(), tile_count), 0);
            sz_status_t const status = sz_parallel_for_tiles(log.runs_per_tile.size(), threads, record_tile_, &log);
            std::size_t once = 0;
            for (unsigned runs : log.runs_per_tile) once += runs == 1;
            expect_equal(status, sz_success_k, "{} tiles on {} threads", tile_count, threads);
            expect_equal(once, log.runs_per_tile.size(), "{} tiles on {} threads", tile_count, threads);
            expect_equal(log.misnumbered_workers, 0u, "{} tiles on {} threads", tile_count, threads);
        }
}

/** The status of a failing tile comes back from the call, at every thread count. */
void test_parallel_failing_tile() {
    for (sz_size_t threads : thread_counts_k) {
        scheduler_log_t log;
        log.runs_per_tile.assign(tiles_count_k, 0);
        log.workers_in_use.assign(sz::min_of(threads ? threads : sz_parallel_concurrency(), tiles_count_k), 0);
        log.failing_tile = 777;
        expect_equal(sz_parallel_for_tiles(log.runs_per_tile.size(), threads, record_tile_, &log), sz_bad_alloc_k,
                     "{} threads", threads);
    }
}

/** Halving tiles start on the granule and follow each other from the first item to the last, for
 *  counts around powers of two and up to the largest size, thread counts and granules. */
void test_parallel_tile_starts() {
    for (sz_size_t count : std::initializer_list<sz_size_t> {0, 1, 2, 7, 8, 9, 63, 64, 65, 1000, 4097, 1000003,
                                                             static_cast<sz_size_t>(-1) - 2})
        for (sz_size_t threads : std::initializer_list<sz_size_t> {1, 2, 3, 7, 48, 64, 4096})
            for (sz_size_t granule : std::initializer_list<sz_size_t> {1, 3, 8, 64}) {
                sz_size_t const tile_count = threads * sizeof(sz_size_t) * 8;
                sz_size_t covered = 0;
                bool ordered = true, aligned = true;
                for (sz_size_t tile_index = 0; tile_index != tile_count; ++tile_index) {
                    sz_size_t const start = sz_parallel_tile_start(tile_index, threads, count, granule);
                    sz_size_t const end = sz_parallel_tile_start(tile_index + 1, threads, count, granule);
                    ordered &= start == covered && start <= end;
                    aligned &= start % granule == 0 || start == count;
                    covered = end;
                }
                expect_true(ordered, "{} items on {} threads by {}", count, threads, granule);
                expect_true(aligned, "{} items on {} threads by {}", count, threads, granule);
                expect_equal(covered, count, "{} items on {} threads by {}", count, threads, granule);
            }
}

/** A packed verb writes the same rows and boundaries at every thread count, short of room or not.
 *  No verb has more neighboring writes, so a sanitizer sees every kind of split here. */
void test_parallel_packed_rows() {
    std::vector<std::string> const texts = [] {
        std::vector<std::string> made(1009);
        for (std::size_t index = 0; index != made.size(); ++index)
            for (std::size_t repeat = 0; repeat != index % 11; ++repeat) made[index] += index % 3 ? "kitten " : "sat ";
        return made;
    }();
    std::vector<sz_string_view_t> views;
    for (std::string const &text : texts) views.push_back({text.data(), text.size()});
    sz_string_view_t const pattern {"k(i)t+", 6};
    sz_strings_view_t haystacks {}, patterns {};
    sz_strings_from_string_views(views.data(), views.size(), &haystacks);
    sz_strings_from_string_views(&pattern, 1, &patterns);

    sz_regex_engine_t engine {};
    expect_equal(sz_regex_engine_init(&engine, &patterns, sz_cased_k, 0, nullptr, nullptr, sz_cap_cpus_k, nullptr),
                 sz_success_k);
    std::vector<sz_match_t> wanted;
    std::vector<sz_size_t> wanted_offsets;
    for (sz_size_t threads : {sz_size_t(1), sz_size_t(4), sz_size_t(64)})
        for (sz_size_t capacity : {texts.size() * 16, std::size_t(100)}) {
            sz_workspace_t needed {};
            sz_size_t overflow = 0;
            sz_stream_or_threads_t const stream {nullptr, threads};
            expect_equal(sz_parallel_regex_workspace(&engine, texts.size(), 0xFFFF, &needed, stream), sz_success_k);
            std::vector<std::max_align_t> storage(needed.device.fastest_bytes / sizeof(std::max_align_t) +
                                                  sz_default_alignment_k);
            void *workspace = storage.data();
            std::size_t space = storage.size() * sizeof(std::max_align_t);
            std::align(sz_default_alignment_k, needed.device.fastest_bytes, workspace, space);
            std::vector<sz_match_t> matches(capacity);
            std::vector<sz_size_t> offsets(texts.size() + 1);
            expect_equal(sz_parallel_regex_search(&engine, &haystacks, matches.data(), capacity, offsets.data(),
                                                  &overflow, workspace, needed.device.fastest_bytes, stream),
                         sz_success_k, "{} threads", threads);
            matches.resize(sz::min_of(capacity, offsets.back()));
            if (wanted_offsets.empty()) wanted = matches, wanted_offsets = offsets;
            bool same = offsets == wanted_offsets;
            for (std::size_t index = 0; index != matches.size(); ++index)
                same &= matches[index].haystack_index == wanted[index].haystack_index &&
                        matches[index].byte_offset == wanted[index].byte_offset &&
                        matches[index].byte_length == wanted[index].byte_length;
            expect_true(same, "{} threads into {} rows", threads, capacity);
        }
    sz_regex_engine_free(&engine, nullptr);
}

/** A stride short of the whole batch is refused on many threads too, though it covers each tile. */
void test_parallel_short_stride() {
    std::vector<sz_string_view_t> const views(100, sz_string_view_t {"sat", 3});
    sz_strings_view_t candidates {}, queries {};
    sz_strings_from_string_views(views.data(), views.size(), &candidates);
    sz_strings_from_string_views(views.data(), 2, &queries);
    sz_levenshtein_engine_t engine {};
    expect_equal(sz_levenshtein_engine_init(&engine, &queries, sz_levenshtein_bytes_k, nullptr, sz_cap_cpus_k, nullptr),
                 sz_success_k);
    std::vector<sz_size_t> distances(2 * views.size());
    alignas(sz_default_alignment_k) static char workspace[1 << 20];
    for (sz_size_t threads : {sz_size_t(1), sz_size_t(4)})
        for (sz_size_t columns : {views.size() - 1, views.size()})
            expect_equal(sz_parallel_levenshtein_distances(&engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                                           distances.data(), columns * sizeof(sz_size_t), workspace,
                                                           sizeof(workspace), {nullptr, threads}),
                         columns < views.size() ? sz_unexpected_dimensions_k : sz_success_k, "{} threads", threads);
    sz_levenshtein_engine_free(&engine, nullptr);
}

} // namespace ashvardanian::stringzilla::test

int main(int argc, char **argv) {
    using namespace ashvardanian::stringzilla::test;
    start_test_run(argc, argv);
    run_test_case("test_parallel_every_tile_once", test_parallel_every_tile_once);
    run_test_case("test_parallel_failing_tile", test_parallel_failing_tile);
    run_test_case("test_parallel_tile_starts", test_parallel_tile_starts);
    run_test_case("test_parallel_packed_rows", test_parallel_packed_rows);
    run_test_case("test_parallel_short_stride", test_parallel_short_stride);
    return finish_test_run();
}
