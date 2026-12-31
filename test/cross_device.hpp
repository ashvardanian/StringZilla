/**
 *  @file test/cross_device.hpp
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief GPU engine checks - the device backend and dispatch scenario CUDA, ROCm and Metal share.
 */
#pragma once
#ifndef STRINGZILLA_TEST_CROSS_DEVICE_HPP_
#define STRINGZILLA_TEST_CROSS_DEVICE_HPP_

#include <cmath>   // `std::fabs`, `std::exp`, `std::log`
#include <cstddef> // `std::size_t`
#include <cstring> // `std::memset`

#include <algorithm> // `std::sort`, `std::copy`
#include <array>     // `std::array`
#include <random>    // `std::uniform_real_distribution`
#include <span>      // `std::span`
#include <string>    // `std::string`
#include <vector>    // `std::vector`

#include "stringzilla/stringzilla.h"     // `sz_strings_view_t`, `sz_status_t`
#include "stringzilla/strings.hpp"       // `strings<>::view`
#include "stringzilla/strings_verbs.hpp" // `sz::strings_to_tape`

#include "harness.hpp" // `capability_gate_t`, `pinned_vector`, `expect_true`
#include "cross.hpp"   // `check_uncased_fold_equivalence_`, `for_each_adversarial_utf8_input_`

#if STRINGZILLA_ARCH_CUDA_
#include <atomic> // `std::atomic`

#include <cupti.h>        // `cuptiSubscribe`, `cuptiEnableDomain`
#include <cuda_runtime.h> // `cudaStreamBeginCapture`, `cudaPointerGetAttributes`
#endif
#if STRINGZILLA_ARCH_ROCM_
#include <hip/hip_runtime.h> // `hipStreamBeginCapture`, `hipPointerGetAttributes`
#endif

namespace ashvardanian::stringzilla::test {

/** One vendor's engine kernels, or the dispatch points in their place, which take the same
 *  arguments: a device engine records its capability, so a verb reaches that vendor's kernel. */
template <typename fold_type_, typename norm_type_, typename sha256_update_type_, typename sha256_digest_type_,
          typename levenshtein_init_type_, typename ngrams_init_type_, typename substrings_init_type_,
          typename regex_init_type_, typename subdocuments_init_type_>
struct device_kernels {

    /** The spelling @ref fail_backend_ and the test names carry. */
    char const *name;
    device_backend_t const &runtime;

    sz_kernel_levenshtein_distances_t levenshtein_distances;
    sz_kernel_ngrams_overlaps_t ngrams_overlaps;
    sz_kernel_ngrams_sketches_t ngrams_sketches;

    /** The three @c contains, each null where the vendor has none. */
    sz_kernel_substrings_contains_t substrings_contains;
    sz_kernel_substrings_counts_t substrings_counts;
    sz_kernel_substrings_search_t substrings_search;
    sz_kernel_substrings_replace_t substrings_replace;
    sz_kernel_substrings_bm25_scores_t substrings_bm25_scores;
    sz_kernel_regex_contains_t regex_contains;
    sz_kernel_regex_counts_t regex_counts;
    sz_kernel_regex_search_t regex_search;
    sz_kernel_regex_replace_t regex_replace;
    sz_kernel_regex_extract_t regex_extract;
    sz_kernel_subdocuments_contains_t subdocuments_contains;
    sz_kernel_subdocuments_counts_t subdocuments_counts;
    sz_kernel_subdocuments_search_t subdocuments_search;
    fold_type_ utf8_uncased_fold;
    norm_type_ utf8_normalize;
    sha256_update_type_ sha256_multistate_update;
    sha256_digest_type_ sha256_multistate_digest;

    /** Each family's engine builder and workspace sizer, of the same vendor as its verbs above. */
    levenshtein_init_type_ levenshtein_init;
    sz_kernel_levenshtein_distances_workspace_t levenshtein_workspace;
    ngrams_init_type_ ngrams_init;
    sz_kernel_ngrams_overlaps_workspace_t ngrams_overlaps_workspace;
    sz_kernel_ngrams_sketches_workspace_t ngrams_sketches_workspace;
    substrings_init_type_ substrings_init;
    sz_kernel_substrings_workspace_t substrings_workspace;
    regex_init_type_ regex_init;
    sz_kernel_regex_workspace_t regex_workspace;
    subdocuments_init_type_ subdocuments_init;
    sz_kernel_subdocuments_workspace_t subdocuments_workspace;
};

/** Binds the dispatch point to the device's enabled capabilities. */
template <auto best_>
inline auto gpu_best(sz_capability_t capabilities) {
    return [capabilities](auto... arguments) noexcept { return call_best<best_>(capabilities, arguments...); };
}

/** Joins @p stream, which is what every device verb leaves the caller to do. */
inline void join_(device_backend_t const &runtime, sz_stream_t stream) {
    expect_equal(sz_stream_synchronize_best(runtime.capabilities, stream), sz_success_k);
}

inline void check_stream_adopt_(device_backend_t const &runtime, void *queue,
                                sz_status_t (*adopt)(sz_size_t, void *, sz_stream_t *)) {
    sz_size_t const ordinal = runtime.selected.ordinal;
    pinned_vector<sz_size_t> const source = filled_vector(1, 42, pinned_allocator_<sz_size_t>(runtime));
    pinned_vector<sz_size_t> target = filled_vector(1, 0, pinned_allocator_<sz_size_t>(runtime));
    sz_stream_t adopted = nullptr;
    expect_equal(adopt(STRINGZILLA_SIZE_MAX, queue, &adopted), sz_missing_gpu_k);
    if (!expect_equal(adopt(ordinal, queue, &adopted), sz_success_k)) return;
    expect_equal(
        sz_memory_copy_best(runtime.arena->block, source.data(), sizeof(sz_size_t), runtime.capabilities, adopted),
        sz_success_k);
    expect_equal(
        sz_memory_copy_best(target.data(), runtime.arena->block, sizeof(sz_size_t), runtime.capabilities, adopted),
        sz_success_k);
    join_(runtime, adopted);
    expect_equal(target.front(), source.front());
    runtime.free(adopted);
}

/** @p strings as one tape in pinned memory, gathered on the host, which the serial oracle walks and
 *  the device gathers its own copy from. */
inline pinned_strings_t staged_(device_backend_t const &runtime, sz_strings_view_t const &strings) {
    auto [gathered, status] = sz::strings_to_tape(strings_view_t(strings), pinned_allocator_<char>(runtime));
    expect_equal(status, status_t::success_k);
    return std::move(gathered);
}
inline pinned_strings_t staged_(device_backend_t const &runtime, std::vector<std::string> const &texts) {
    return staged_(runtime, strings_from_(texts));
}
inline pinned_strings_t staged_(device_backend_t const &runtime, std::span<sz_string_view_t const> views) {
    return staged_(runtime, strings_from_(views));
}

/** The device's own copy of @p pinned, a 32-bit tape, gathered there by its kernels into blocks and
 *  scratch of the backend's arena, which its verbs read until the case rewinds the arena. */
inline sz_strings_view_t uploaded_(device_backend_t const &runtime, sz_strings_view_t const &pinned) {
    sz_size_t const count = pinned.count;
    sz_size_t const bytes = count ? pinned.data.u32_tape.offsets[count] - pinned.data.u32_tape.offsets[0] : 0;
    sz_size_t capacity = 0;
    sz_workspace_t needed {};
    expect_equal(
        sz_strings_to_tape_workspace_best(count, bytes, &capacity, &needed, runtime.capabilities, runtime.stream),
        sz_success_k);
    sz_strings_span_t span {};
    span.layout = sz_strings_u32_tape_k, span.count = count, span.payload_bytes = bytes;
    span.data.u32_tape.data = static_cast<sz_ptr_t>(device_arena_allocate_(bytes, runtime.arena, runtime.stream));
    span.data.u32_tape.offsets = static_cast<sz_u32_t *>(
        device_arena_allocate_((count + 1) * sizeof(sz_u32_t), runtime.arena, runtime.stream));
    void *const scratch = device_arena_allocate_(needed.device.smallest_bytes, runtime.arena, runtime.stream);
    expect_equal(sz_strings_to_tape_best(&pinned, nullptr, count, &span, scratch, needed.device.smallest_bytes,
                                         runtime.capabilities, runtime.stream),
                 sz_success_k);
    join_(runtime, runtime.stream);
    sz_strings_view_t device;
    sz_strings_from_span(&span, &device);
    return device;
}

/** @p body, handed the case's generator when it takes one, rewinding the backend's arena once it
 *  returns, with every tape it carved joined. */
template <typename body_type_>
auto with_rewound_arena_(device_backend_t const &runtime, body_type_ body) {
    return [&runtime, body]([[maybe_unused]] split_mix_generator_t &generator) {
        if constexpr (std::is_invocable_v<body_type_ const &, split_mix_generator_t &>) body(generator);
        else body();
        runtime.arena->consumed = 0;
    };
}

/** A device @p contains call's bitmap against @p expected, the serial one, byte for byte: ending
 *  where its buffer ends, so a write past it trips the sanitizers, starting there and one byte in,
 *  so both alignments of its head run, and filled with ones, so an unwritten tail bit shows. */
inline void check_contains_(device_backend_t const &runtime, std::vector<sz_u1x8_t> const &expected,
                            auto const &contains) {
    for (std::size_t const offset : {0, 1}) {
        pinned_vector<sz_u1x8_t> buffer = filled_vector(offset + expected.size(), 0xFF,
                                                        pinned_allocator_<sz_u1x8_t>(runtime));
        expect_equal(contains(buffer.data() + offset), sz_success_k);
        join_(runtime, runtime.stream);
        expect_true(std::equal(buffer.begin() + offset, buffer.end(), expected.begin()));
        expect_true(std::all_of(buffer.begin(), buffer.begin() + offset, [](sz_u1x8_t byte) { return byte == 0xFF; }));
    }
}

/** How the candidate lengths of a skewed batch differ by orders of magnitude. */
enum class device_skew_t {

    /** One candidate as long as all the others together per unit of @c STRINGZILLA_SCALE, wherever
     *  the draw puts it, among a hundred thousand of at most thirty-two bytes. */
    lone_long_k,

    /** A hundred and twenty-eight drawn log-uniform up to a mebibyte. */
    log_uniform_k,
};

/** Candidate lengths of one @p skew. A round that hands one thread one candidate costs its longest,
 *  so these are the batches a balanced round exists for. */
inline std::vector<std::size_t> device_skewed_lengths_(split_mix_generator_t &generator, device_skew_t skew) {
    if (skew == device_skew_t::lone_long_k) {
        std::vector<std::size_t> lengths(100000);
        std::size_t total = 0;
        for (std::size_t &length : lengths) length = generator() % 33, total += length;
        std::size_t const lone = generator() % lengths.size();
        lengths[lone] = scaled_iterations(total - lengths[lone]);
        return lengths;
    }
    std::vector<std::size_t> lengths(128);
    std::uniform_real_distribution<double> exponent(0.0, std::log((double)((std::size_t)1 << 20)));
    for (std::size_t &length : lengths) length = (std::size_t)std::exp(exponent(generator));
    return lengths;
}

/** Pads the last of @p texts with spaces until their bytes end three past a word boundary, so a
 *  load of the word holding the last byte runs past the payload. */
inline void end_off_word_(std::vector<std::string> &texts) {
    std::size_t bytes = 0;
    for (std::string const &text : texts) bytes += text.size();
    for (; bytes % 4 != 3; ++bytes) texts.back() += ' ';
}

/** One view per string of @p tape, for an accessor over its bytes or a reordered copy of it. */
inline std::vector<sz_string_view_t> views_of_(pinned_strings_t const &tape) {
    std::vector<sz_string_view_t> views;
    for (string_view_t const text : tape) views.push_back({text.data(), text.size()});
    return views;
}

#pragma region Levenshtein Helpers

/** What a corpus symbol is: a byte the tables class directly, or a rune the page table classes. */
enum class levenshtein_device_alphabet_t { bytes_k, runes_k };

/** The alphabet enumerator an engine is prepared over, matching the corpus alphabet of a check. */
inline sz_levenshtein_symbol_t levenshtein_device_symbol_(levenshtein_device_alphabet_t alphabet) {
    return alphabet == levenshtein_device_alphabet_t::runes_k ? sz_levenshtein_runes_k : sz_levenshtein_bytes_k;
}

/** Corpus symbols: every byte value, or runes across four scripts and all three encoded widths. */
inline std::vector<std::string> levenshtein_device_symbols_(levenshtein_device_alphabet_t alphabet) {
    std::vector<std::string> symbols;
    if (alphabet == levenshtein_device_alphabet_t::bytes_k) {
        for (unsigned value = 0; value != 256; ++value) symbols.push_back(std::string(1, (char)value));
        return symbols;
    }
    char const *const runes[] = {"a", "z",  "é",  "ß",  "α",          "ω",          "ж",
                                 "я", "中", "漢", "字", "\U0001f600", "\U0001f30d", "\U0001d11e"};
    for (char const *const rune : runes) symbols.push_back(std::string(rune));
    return symbols;
}

/**
 *  @brief Near-duplicates of the queries: the candidates in a pinned tape and their device copy,
 *      and the matrix.
 *
 *  The candidates are edits of the queries, so the distances are small and every word of the Myers
 *  state moves. The serial reference walks the pinned candidates and every device round reads their
 *  device copy. Edits land on whole symbols, so a rune corpus stays well-formed and the engine is
 *  told its exact symbol count.
 */
struct levenshtein_device_corpus_t {

    /** The queries, which an engine's builder reads on the host. */
    std::vector<std::string> queries;

    /** The candidates, which the serial reference walks. */
    pinned_strings_t pinned;

    /** The candidates gathered on the device, which every device round reads. */
    sz_strings_view_t device {};

    /** @b [queries, candidates], written by whichever round ran. */
    pinned_vector<sz_size_t> distances;

    sz_strings_view_t query_strings() const { return strings_from_(queries); }

    levenshtein_device_corpus_t(device_backend_t const &runtime, std::size_t count, std::size_t query_symbols,
                                std::size_t query_count, levenshtein_device_alphabet_t alphabet)
        : distances(filled_vector(query_count * count, {}, pinned_allocator_<sz_size_t>(runtime))) {
        std::vector<std::string> const symbols = levenshtein_device_symbols_(alphabet);
        std::vector<std::string> const drawn = fill_queries_(symbols, query_symbols, query_count);
        std::vector<std::string> candidates(count), edited;
        for (std::size_t index = 0; index != count; ++index) {
            edited = drawn;
            for (std::size_t edit = 0, edits = index % 17; edit != edits && edited.size() > 1; ++edit) {
                std::size_t const at = (index * 31 + edit * 7) % edited.size();
                if (edit % 2) { edited.erase(edited.begin() + (std::ptrdiff_t)at); }
                else { edited[at] = symbols[(edit + index) % symbols.size()]; }
            }
            for (std::string const &symbol : edited) candidates[index] += symbol;
        }
        end_off_word_(candidates);
        stage_(runtime, candidates);
    }

    /** Candidates of @p candidate_symbols symbols each, one in four of them drawn from the queries'
     *  own, so a distance moves well below the longer side's length. */
    levenshtein_device_corpus_t(device_backend_t const &runtime, split_mix_generator_t &generator,
                                std::vector<std::size_t> const &candidate_symbols, std::size_t query_symbols,
                                std::size_t query_count, levenshtein_device_alphabet_t alphabet)
        : distances(filled_vector(query_count * candidate_symbols.size(), {}, pinned_allocator_<sz_size_t>(runtime))) {
        std::vector<std::string> const symbols = levenshtein_device_symbols_(alphabet);
        std::vector<std::string> const drawn = fill_queries_(symbols, query_symbols, query_count);
        std::vector<std::string> candidates(candidate_symbols.size());
        for (std::size_t index = 0; index != candidate_symbols.size(); ++index)
            for (std::size_t symbol = 0; symbol != candidate_symbols[index]; ++symbol)
                candidates[index] += generator() % 4 == 0 ? drawn[generator() % drawn.size()]
                                                          : symbols[generator() % symbols.size()];
        stage_(runtime, candidates);
    }

    /** Fills @p query_count queries, every one as long as @p query_symbols and every one
     *  different, and returns the symbols they were edited from. */
    std::vector<std::string> fill_queries_(std::vector<std::string> const &symbols, std::size_t query_symbols,
                                           std::size_t query_count) {
        std::vector<std::string> drawn(query_symbols);
        for (std::size_t symbol = 0; symbol != query_symbols; ++symbol)
            drawn[symbol] = symbols[(symbol * 37 + 11) % symbols.size()];
        // Every query is the same length, so one batch still spans one rung, and every one differs.
        queries.assign(query_count, std::string());
        for (std::size_t query = 0; query != query_count; ++query) {
            std::vector<std::string> edited = drawn;
            for (std::size_t symbol = query; symbol < edited.size(); symbol += query_count + 1)
                edited[symbol] = symbols[(symbol + query * 5 + 3) % symbols.size()];
            for (std::string const &symbol : edited) queries[query] += symbol;
        }
        return drawn;
    }

    /** Stages @p candidates in the pinned tape and gathers the device copy from it. */
    void stage_(device_backend_t const &runtime, std::vector<std::string> const &candidates) {
        pinned = staged_(runtime, candidates);
        device = uploaded_(runtime, pinned.view().raw);
    }

    /** Candidates one round scores, which is also the row stride of the matrix it writes. */
    std::size_t count() const { return pinned.size(); }
};

/** The serial backend's answers for the same corpus, read off the pinned tape the device copied,
 *  into @p expected, one per distance the corpus holds. */
inline void levenshtein_serial_reference_(levenshtein_device_corpus_t const &corpus, sz_levenshtein_symbol_t symbol,
                                          std::span<sz_size_t> expected) {
    sz_strings_view_t const query_strings = corpus.query_strings();
    handle_checked_heap_t heap;
    sz_levenshtein_engine_t engine {};
    expect_equal(sz_levenshtein_engine_init_serial(&engine, &query_strings, symbol, &heap.allocator, nullptr),
                 sz_success_k);
    std::memset(expected.data(), 0, expected.size_bytes());
    sz_strings_view_t const candidates = corpus.pinned.view().raw;
    expect_equal(levenshtein_scored_(levenshtein_serial_, &engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                     expected.data(), corpus.count() * sizeof(sz_size_t)),
                 sz_success_k);
    sz_levenshtein_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

/** A device block of the smallest bytes @p sizing reports for @p engine 's rounds over up to
 *  @p count candidates, null when it reports none. */
struct levenshtein_device_workspace_t {
    sz_size_t bytes = 0;
    std::unique_ptr<char, device_block_release_t> block;

    levenshtein_device_workspace_t(device_backend_t const &runtime, sz_kernel_levenshtein_distances_workspace_t sizing,
                                   sz_levenshtein_engine_t const &engine, sz_size_t count) {
        device_policy_allocator<char> const allocator(runtime.device, runtime.stream);
        sz_workspace_t needed {};
        expect_equal(sizing(&engine, count, 0, &needed, runtime.stream), sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        bytes = needed.device.smallest_bytes;
        if (bytes) block = {allocator.allocate(bytes), {allocator, bytes}};
    }
};

#pragma endregion Levenshtein Helpers

#pragma region Levenshtein Expectations

/** Symbol-pairs one sweep scores before it drops the widest batch, so the serial reference stays
 *  quadratic in time but bounded in it as the rungs widen. */
enum { levenshtein_device_sweep_budget_k = 4u * 1024u * 1024u };

/** Queries one sweep prepares at a time, so @c grid.y carries an axis wider than one per rung. */
enum { levenshtein_device_sweep_queries_k = 3 };

/**
 *  @brief Every query length the sweeps walk, either side of each boundary a rung is cut at.
 *
 *  An empty query takes no rung, its distance being each candidate's length. The narrow rungs share
 *  one register between candidates, four ways through eight symbols and two ways through sixteen,
 *  so the symbols either side of 8 and 16. The threaded rung cuts at every word through its
 *  fifteenth, past which the warped rung takes over, so the bytes either side of 64, 128 and 960,
 *  and of 1024, a word boundary inside the warped rung. The warped rung hands its lanes one more
 *  word each at every thirty-second word past that, so the bytes either side of every multiple of
 *  2048 up to the ceiling itself.
 */
inline constexpr std::size_t levenshtein_device_query_symbols_k[] = {
    0,    1,    2,    4,     8,     9,     16,    17,    63,    64,    65,    127,   128,
    129,  960,  961,  1023,  1024,  1025,  2047,  2048,  2049,  4095,  4096,  4097,  6144,
    6145, 8192, 8193, 10240, 10241, 12288, 12289, 14336, 14337, 16383, 16384, 16385,
};

#pragma endregion Levenshtein Expectations

#pragma region Levenshtein Checks

/** One backend's distances against serial's, on a corpus that never leaves the device. */
inline void check_levenshtein_device_equivalence_(auto const &backend, levenshtein_device_alphabet_t alphabet,
                                                  sz_levenshtein_symbol_t symbol) {
    std::vector<sz_size_t> expected;
    for (std::size_t const query_symbols : levenshtein_device_query_symbols_k)
        for (std::size_t count : {1u, 129u, 2048u}) {
            std::size_t const queries = levenshtein_device_sweep_queries_k;
            if (count * query_symbols * queries > (std::size_t)levenshtein_device_sweep_budget_k) continue;
            levenshtein_device_corpus_t corpus(backend.runtime, count, query_symbols, queries, alphabet);
            sz_strings_view_t const query_strings = corpus.query_strings();
            sz_levenshtein_engine_t engine {};
            sz_status_t const prepared = backend.levenshtein_init(&engine, &query_strings, symbol, STRINGZILLA_NULL,
                                                                  backend.runtime.stream);
            if (prepared != sz_success_k)
                fail_backend_(backend.name, "a device batch drew a status the rungs do not imply");
            if (prepared != sz_success_k) continue;
            sz_strings_view_t const candidates = corpus.device;
            expected.resize(corpus.distances.size());
            levenshtein_serial_reference_(corpus, symbol, expected);
            levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine,
                                                           corpus.count());
            // Unbounded, then half the query's length, which leaves candidates on both sides.
            for (sz_size_t const bound : {STRINGZILLA_SIZE_MAX, (sz_size_t)(query_symbols / 2)}) {
                sz_status_t const produced = backend.levenshtein_distances(
                    &engine, &candidates, nullptr, nullptr, bound, corpus.distances.data(),
                    corpus.count() * sizeof(sz_size_t), workspace.block.get(), workspace.bytes, backend.runtime.stream);
                join_(backend.runtime, backend.runtime.stream);
                if (produced != sz_success_k) fail_backend_(backend.name, "a device-resident round was refused");
                for (std::size_t index = 0; index != expected.size(); ++index)
                    if (corpus.distances[index] != (expected[index] > bound ? bound + 1 : expected[index]))
                        fail_backend_(backend.name, "a distance differs from serial under its bound");
            }
            // The planes the rounds read live in the engine's block, released after the joins.
            sz_levenshtein_engine_free(&engine, backend.runtime.stream);
        }
}

/** Short queries over a wide batch with varied candidate lengths and alignments. */
inline void check_levenshtein_device_short_queries_(split_mix_generator_t &generator, auto const &backend) {
    enum { arena_bytes_k = 256, longest_candidate_k = 33, offsets_k = 97 };
    handle_checked_heap_t heap;

    // A partial second pass of the grid-strided order kernels.
    std::size_t const count = 64 * 1024 + 1;
    for (std::size_t const query_symbols : {(std::size_t)8, (std::size_t)16}) {

        // Every third byte is one of the query's own, so a candidate draws both classed
        // and absent symbols.
        std::string query(query_symbols, '\0'), arena(arena_bytes_k, '\0');
        randomize_string(generator, query);
        randomize_string(generator, arena);
        for (std::size_t index = 0; index < arena.size(); index += 3) arena[index] = query[index % query.size()];

        std::vector<sz_string_view_t> query_views(1), views(count);
        pinned_vector<sz_size_t> distances = filled_vector(count, {}, pinned_allocator_<sz_size_t>(backend.runtime));
        query_views[0].start = query.data(), query_views[0].length = query.size();
        for (std::size_t index = 0; index != count; ++index)
            views[index].start = arena.data() + index % offsets_k, views[index].length = index % longest_candidate_k;
        sz_strings_view_t const queries = strings_from_(query_views);
        sz_strings_view_t host_candidates {};
        sz_strings_from_string_views(views.data(), views.size(), &host_candidates);
        pinned_strings_t const staged = staged_(backend.runtime, host_candidates);
        sz_strings_view_t const candidate_strings = uploaded_(backend.runtime, staged.view().raw);

        sz_levenshtein_engine_t engine {};
        expect_equal(backend.levenshtein_init(&engine, &queries, sz_levenshtein_bytes_k, STRINGZILLA_NULL,
                                              backend.runtime.stream),
                     sz_success_k);
        levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine, count);
        sz_status_t const produced = backend.levenshtein_distances(
            &engine, &candidate_strings, nullptr, nullptr, STRINGZILLA_SIZE_MAX, distances.data(),
            count * sizeof(sz_size_t), workspace.block.get(), workspace.bytes, backend.runtime.stream);
        // The planes the round reads live in the engine's block, so the join comes before
        // it is released.
        join_(backend.runtime, backend.runtime.stream);
        sz_levenshtein_engine_free(&engine, backend.runtime.stream);
        if (produced != sz_success_k) fail_backend_(backend.name, "a short-query batch was refused");

        sz_levenshtein_engine_t host_engine {};
        expect_equal(
            sz_levenshtein_engine_init_serial(&host_engine, &queries, sz_levenshtein_bytes_k, &heap.allocator, nullptr),
            sz_success_k);
        std::vector<sz_size_t> expected(count);
        expect_equal(levenshtein_scored_(levenshtein_serial_, &host_engine, &host_candidates, nullptr, nullptr,
                                         STRINGZILLA_SIZE_MAX, expected.data(), count * sizeof(sz_size_t)),
                     sz_success_k);
        sz_levenshtein_engine_free(&host_engine, nullptr);
        for (std::size_t index = 0; index != count; ++index)
            if (distances[index] != expected[index])
                fail_backend_(backend.name, "a short-query distance differs from serial");
    }
    expect_equal(heap.live_allocations, 0);
}

/** Symbol-words a skewed batch scores at one query width before that width is skipped, so the
 *  serial reference stays within seconds. */
enum { levenshtein_device_skewed_budget_k = 256u * 1024u * 1024u };

/** Skewed batches against serial, at query widths the threaded rung and the warped one take. */
inline void check_levenshtein_device_skewed_(split_mix_generator_t &generator, auto const &backend,
                                             levenshtein_device_alphabet_t alphabet) {
    sz_levenshtein_symbol_t const symbol = levenshtein_device_symbol_(alphabet);
    std::vector<sz_size_t> expected;
    for (device_skew_t const skew : {device_skew_t::lone_long_k, device_skew_t::log_uniform_k}) {
        std::vector<std::size_t> const lengths = device_skewed_lengths_(generator, skew);
        std::size_t total = 0;
        for (std::size_t const length : lengths) total += length;
        for (std::size_t const query_symbols : {(std::size_t)40, (std::size_t)600, (std::size_t)1500}) {
            if (total * sz_levenshtein_query_words(query_symbols) > (std::size_t)levenshtein_device_skewed_budget_k)
                continue;
            levenshtein_device_corpus_t corpus(backend.runtime, generator, lengths, query_symbols, 2, alphabet);
            sz_strings_view_t const query_strings = corpus.query_strings();
            sz_levenshtein_engine_t engine {};
            expect_equal(
                backend.levenshtein_init(&engine, &query_strings, symbol, STRINGZILLA_NULL, backend.runtime.stream),
                sz_success_k);
            sz_strings_view_t const candidates = corpus.device;
            levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine,
                                                           corpus.count());
            sz_status_t const produced = backend.levenshtein_distances(
                &engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX, corpus.distances.data(),
                corpus.count() * sizeof(sz_size_t), workspace.block.get(), workspace.bytes, backend.runtime.stream);
            join_(backend.runtime, backend.runtime.stream);
            sz_levenshtein_engine_free(&engine, backend.runtime.stream);
            if (produced != sz_success_k) fail_backend_(backend.name, "a skewed batch was refused");

            expected.resize(corpus.distances.size());
            levenshtein_serial_reference_(corpus, symbol, expected);
            for (std::size_t index = 0; index != expected.size(); ++index)
                if (corpus.distances[index] != expected[index])
                    fail_backend_(backend.name, "a skewed batch's distance differs from serial");
        }
    }
}

inline void check_levenshtein_device_mixed_(auto const &backend) {
    std::string unicode;
    for (std::size_t index = 0; index != 16641; ++index) unicode += "é";
    std::array<std::string, 9> const texts {std::string(65, 'b'),    "",
                                            std::string(32769, 'c'), "k\xFFtten",
                                            std::string(16384, 'a'), std::string(63, 'd'),
                                            std::string(32768, 'e'), unicode,
                                            std::string(64, 'f')};
    std::array<sz_string_view_t, texts.size()> views;
    for (std::size_t index = 0; index != texts.size(); ++index)
        views[index] = {texts[index].data(), texts[index].size()};
    sz_strings_view_t queries {};
    sz_strings_from_string_views(views.data(), views.size(), &queries);
    std::array<std::string, 19> candidates_text {"x",
                                                 std::string(16385, 'a'),
                                                 "",
                                                 "kitten",
                                                 "é",
                                                 "f",
                                                 std::string(65, 'b'),
                                                 "\xFF",
                                                 std::string(32768, 'e'),
                                                 "dd",
                                                 "abc",
                                                 std::string(64, 'f'),
                                                 "ef",
                                                 std::string(16384, 'a'),
                                                 "éé",
                                                 std::string(63, 'd'),
                                                 std::string(32769, 'c'),
                                                 "c",
                                                 "ba"};
    std::array<sz_string_view_t, candidates_text.size()> candidate_views;
    std::size_t const stride = candidates_text.size() + 3;
    pinned_vector<sz_size_t> distances = filled_vector(texts.size() * stride, STRINGZILLA_SIZE_MAX,
                                                       pinned_allocator_<sz_size_t>(backend.runtime));
    for (sz_levenshtein_symbol_t symbol : {sz_levenshtein_bytes_k, sz_levenshtein_runes_k}) {
        handle_checked_heap_t heap;
        sz_levenshtein_engine_t host {}, device {};
        expect_equal(sz_levenshtein_engine_init_serial(&host, &queries, symbol, &heap.allocator, nullptr),
                     sz_success_k);
        expect_equal(backend.levenshtein_init(&device, &queries, symbol, nullptr, backend.runtime.stream),
                     sz_success_k);
        std::vector<sz_size_t> expected(distances.size(), STRINGZILLA_SIZE_MAX);
        levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, device,
                                                       candidate_views.size());
        for (bool reverse : {false, true}) {
            for (std::size_t index = 0; index != candidate_views.size(); ++index) {
                std::string const &text = candidates_text[reverse ? candidate_views.size() - 1 - index : index];
                candidate_views[index] = {text.data(), text.size()};
            }
            sz_strings_view_t reference {};
            sz_strings_from_string_views(candidate_views.data(), candidate_views.size(), &reference);
            pinned_strings_t const staged = staged_(backend.runtime, reference);
            sz_strings_view_t const candidates = uploaded_(backend.runtime, staged.view().raw);
            std::fill(distances.begin(), distances.end(), STRINGZILLA_SIZE_MAX);
            if (!reverse)
                expect_equal(levenshtein_scored_(levenshtein_serial_, &host, &reference, nullptr, nullptr,
                                                 STRINGZILLA_SIZE_MAX, expected.data(), stride * sizeof(sz_size_t)),
                             sz_success_k);
            else
                for (std::size_t row = 0; row != texts.size(); ++row)
                    std::reverse(expected.begin() + row * stride,
                                 expected.begin() + row * stride + candidate_views.size());
            expect_equal(backend.levenshtein_distances(&device, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                                       distances.data(), stride * sizeof(sz_size_t),
                                                       workspace.block.get(), workspace.bytes, backend.runtime.stream),
                         sz_success_k);
            join_(backend.runtime, backend.runtime.stream);
            expect_true(std::equal(distances.begin(), distances.end(), expected.begin()));
        }
        sz_levenshtein_engine_free(&device, backend.runtime.stream);
        sz_levenshtein_engine_free(&host, nullptr);
        expect_equal(heap.live_allocations, 0);
    }
    {
        std::array<std::string, 40> texts;
        std::array<sz_string_view_t, 40> query_views, candidate_views;
        for (std::size_t index = 0; index != texts.size(); ++index) {
            texts[index].assign(17000 + index, 'a');
            query_views[index] = {texts[index].data(), texts[index].size()};
        }
        std::reverse_copy(query_views.begin(), query_views.end(), candidate_views.begin());
        sz_strings_view_t queries {};
        sz_strings_from_string_views(query_views.data(), query_views.size(), &queries);
        pinned_strings_t const staged = staged_(backend.runtime, candidate_views);
        sz_strings_view_t const candidates = uploaded_(backend.runtime, staged.view().raw);
        std::size_t const stride = 43;
        pinned_vector<sz_size_t> distances = filled_vector(texts.size() * stride, STRINGZILLA_SIZE_MAX,
                                                           pinned_allocator_<sz_size_t>(backend.runtime));
        sz_levenshtein_engine_t engine {};
        expect_equal(
            backend.levenshtein_init(&engine, &queries, sz_levenshtein_bytes_k, nullptr, backend.runtime.stream),
            sz_success_k);
        levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine,
                                                       candidate_views.size());
        expect_equal(backend.levenshtein_distances(&engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                                   distances.data(), stride * sizeof(sz_size_t), workspace.block.get(),
                                                   workspace.bytes, backend.runtime.stream),
                     sz_success_k);
        join_(backend.runtime, backend.runtime.stream);
        for (std::size_t row = 0; row != texts.size(); ++row) {
            for (std::size_t column = 0; column != candidate_views.size(); ++column) {
                std::size_t const query_length = query_views[row].length,
                                  candidate_length = candidate_views[column].length;
                expect_equal(distances[row * stride + column], query_length > candidate_length
                                                                   ? query_length - candidate_length
                                                                   : candidate_length - query_length);
            }
            for (std::size_t column = candidate_views.size(); column != stride; ++column)
                expect_equal(distances[row * stride + column], STRINGZILLA_SIZE_MAX);
        }
        sz_levenshtein_engine_free(&engine, backend.runtime.stream);
    }
}

/** One backend refusing host memory, accessors, outputs and workspaces alike, rather than staging
 *  them: a workspace a byte short, null, misaligned or in pageable host memory. */
inline void check_levenshtein_device_memory_safety_(split_mix_generator_t &generator, auto const &backend) {
    levenshtein_device_corpus_t corpus(backend.runtime, 8, 200, 1, levenshtein_device_alphabet_t::bytes_k);
    std::fill(corpus.distances.begin(), corpus.distances.end(), STRINGZILLA_SIZE_MAX);
    sz_strings_view_t const query_strings = corpus.query_strings();
    sz_levenshtein_engine_t engine {};
    expect_equal(backend.levenshtein_init(&engine, &query_strings, sz_levenshtein_bytes_k, STRINGZILLA_NULL,
                                          backend.runtime.stream),
                 sz_success_k);
    std::string text(64, '\0');
    randomize_string(generator, text);
    std::array<sz_string_view_t, 1> const host_views {sz_string_view_t {text.data(), text.size()}};
    sz_strings_view_t host_candidates {};
    sz_strings_from_string_views(host_views.data(), host_views.size(), &host_candidates);
    std::vector<sz_size_t> host_distances(corpus.distances.size(), STRINGZILLA_SIZE_MAX);
    sz_strings_view_t const candidates = corpus.device;
    levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine,
                                                   corpus.count());
    expect_true(workspace.bytes != 0);
    if (backend.runtime.capabilities & sz_cap_metal_k) {
        pinned_vector<char> const payload = filled_vector(1, 'a', pinned_allocator_<char>(backend.runtime));
        sz_u32_t const past_payload[] = {0, 2};
        pinned_vector<sz_u32_t> const offsets = copied_vector(past_payload,
                                                              pinned_allocator_<sz_u32_t>(backend.runtime));
        sz_strings_view_t const short_tape = strings_view_t(payload.data(), offsets.data(), 1).raw;
        expect_equal(backend.levenshtein_distances(&engine, &short_tape, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                                   corpus.distances.data(), corpus.count() * sizeof(sz_size_t),
                                                   workspace.block.get(), workspace.bytes, backend.runtime.stream),
                     sz_device_memory_mismatch_k);
        join_(backend.runtime, backend.runtime.stream);
    }
    expect_equal(backend.levenshtein_distances(&engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                               host_distances.data(), corpus.count() * sizeof(sz_size_t),
                                               workspace.block.get(), workspace.bytes, backend.runtime.stream),
                 sz_device_memory_mismatch_k);
    expect_equal(backend.levenshtein_distances(&engine, &host_candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                               corpus.distances.data(), corpus.count() * sizeof(sz_size_t),
                                               workspace.block.get(), workspace.bytes, backend.runtime.stream),
                 sz_device_memory_mismatch_k);
    expect_equal(backend.levenshtein_distances(&engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                               corpus.distances.data(), (corpus.count() - 1) * sizeof(sz_size_t),
                                               workspace.block.get(), workspace.bytes, backend.runtime.stream),
                 sz_unexpected_dimensions_k);
    // An accessor is host code, so it is refused even over bytes the device reaches.
    std::vector<sz_string_view_t> const resident_views = views_of_(corpus.pinned);
    sz_strings_view_t const resident_accessor = strings_from_(resident_views);
    expect_equal(backend.levenshtein_distances(&engine, &resident_accessor, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                               corpus.distances.data(), corpus.count() * sizeof(sz_size_t),
                                               workspace.block.get(), workspace.bytes, backend.runtime.stream),
                 sz_device_memory_mismatch_k);
    std::vector<sz_byte_t> pageable(workspace.bytes);
    levenshtein_device_workspace_t const padded(backend.runtime, backend.levenshtein_workspace, engine,
                                                corpus.count() + 8);
    expect_true(padded.bytes >= workspace.bytes + sizeof(sz_size_t));
    for (auto const &[pointer, bytes, refusal] :
         {std::tuple<void *, sz_size_t, sz_status_t> {workspace.block.get(), workspace.bytes - 1,
                                                      sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_status_t> {nullptr, workspace.bytes, sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_status_t> {padded.block.get() + sizeof(sz_size_t), workspace.bytes,
                                                      sz_misaligned_k},
          std::tuple<void *, sz_size_t, sz_status_t> {pageable.data(), workspace.bytes, sz_device_memory_mismatch_k}})
        expect_equal(backend.levenshtein_distances(&engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                                   corpus.distances.data(), corpus.count() * sizeof(sz_size_t), pointer,
                                                   bytes, backend.runtime.stream),
                     refusal);
    join_(backend.runtime, backend.runtime.stream);
    sz_levenshtein_engine_free(&engine, backend.runtime.stream);
    for (sz_size_t const untouched : host_distances) expect_equal(untouched, STRINGZILLA_SIZE_MAX);
    for (sz_size_t const untouched : corpus.distances) expect_equal(untouched, STRINGZILLA_SIZE_MAX);
}

/** One workspace sized for a hundred candidates, reused from a round of 99 short ones and a long
 *  one to a round of a hundred long ones, which the device orders differently, each on a tape in
 *  device memory, agreeing with serial. */
inline void check_levenshtein_device_layouts_(auto const &backend) {
    enum { count_k = 100 };
    std::vector<std::string> const queries {std::string(17000, 'a') + "b", "kitten"};
    sz_strings_view_t const query_strings = strings_from_(queries);
    sz_levenshtein_engine_t engine {}, host {};
    handle_checked_heap_t heap;
    expect_equal(
        backend.levenshtein_init(&engine, &query_strings, sz_levenshtein_bytes_k, nullptr, backend.runtime.stream),
        sz_success_k);
    expect_equal(levenshtein_serial_.init(&host, &query_strings, sz_levenshtein_bytes_k, &heap.allocator, nullptr),
                 sz_success_k);
    levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine, count_k);
    pinned_vector<sz_size_t> distances = filled_vector(queries.size() * count_k, {},
                                                       pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<sz_size_t> expected(distances.size());
    for (std::size_t const short_count : {count_k - 1, 0}) {
        std::vector<std::string> candidates(count_k);
        for (std::size_t index = 0; index != count_k; ++index)
            candidates[index] = index < short_count ? std::string(index % 33, 'a')
                                                    : std::string(16384 + 37 * index, 'a') + "kitten";
        pinned_strings_t const staged = staged_(backend.runtime, candidates);
        sz_strings_view_t const pinned = staged.view().raw;
        expect_equal(levenshtein_scored_(levenshtein_serial_, &host, &pinned, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                         expected.data(), count_k * sizeof(sz_size_t)),
                     sz_success_k);
        sz_strings_view_t const tape = uploaded_(backend.runtime, pinned);
        std::fill(distances.begin(), distances.end(), STRINGZILLA_SIZE_MAX);
        expect_equal(backend.levenshtein_distances(&engine, &tape, nullptr, nullptr, STRINGZILLA_SIZE_MAX,
                                                   distances.data(), count_k * sizeof(sz_size_t), workspace.block.get(),
                                                   workspace.bytes, backend.runtime.stream),
                     sz_success_k);
        join_(backend.runtime, backend.runtime.stream);
        if (!std::equal(expected.begin(), expected.end(), distances.begin()))
            fail_backend_(backend.name, "a reused workspace changed a distance");
    }
    sz_levenshtein_engine_free(&engine, backend.runtime.stream);
    sz_levenshtein_engine_free(&host, nullptr);
}

#if STRINGZILLA_ARCH_CUDA_

/** Counts while it lives the runtime calls that allocate, wait or copy to the host. */
struct execution_tracer_t {
    CUpti_SubscriberHandle subscriber {};
    CUptiResult status = CUPTI_SUCCESS;
    std::atomic<std::size_t> allocations {0}, waits {0}, readbacks {0};

    static void CUPTIAPI on_call(void *self, CUpti_CallbackDomain, CUpti_CallbackId id, void const *info) {
        auto &tracer = *static_cast<execution_tracer_t *>(self);
        if (static_cast<CUpti_CallbackData const *>(info)->callbackSite != CUPTI_API_ENTER) return;
        switch (id) {
        case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocManaged_v6000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020: ++tracer.allocations; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020: ++tracer.waits; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020: ++tracer.readbacks; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020: {
            auto const *const copy = static_cast<cudaMemcpyAsync_v3020_params const *>(
                static_cast<CUpti_CallbackData const *>(info)->functionParams);
            cudaPointerAttributes target {};
            bool const to_host = copy->kind == cudaMemcpyDeviceToHost ||
                                 (copy->kind == cudaMemcpyDefault &&
                                  (cudaPointerGetAttributes(&target, copy->dst) != cudaSuccess ||
                                   target.type == cudaMemoryTypeHost || target.type == cudaMemoryTypeUnregistered));
            tracer.readbacks += to_host;
            break;
        }
        default: break;
        }
    }

    execution_tracer_t() noexcept {
        status = cuptiSubscribe(&subscriber, on_call, this);
        if (status == CUPTI_SUCCESS) status = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
    }
    execution_tracer_t(execution_tracer_t const &) = delete;
    execution_tracer_t &operator=(execution_tracer_t const &) = delete;
    ~execution_tracer_t() noexcept {
        if (subscriber) cuptiUnsubscribe(subscriber);
    }
};

/** Runs @p call on a caller-owned CUDA queue, passing its adopted stream beside it. */
inline void with_adopted_queue_(device_backend_t const &runtime, auto const &call) {
    int caller = 0;
    if (!expect_equal(cudaGetDevice(&caller), cudaSuccess)) return;
    if (!expect_equal(cudaSetDevice((int)runtime.selected.ordinal), cudaSuccess)) return;
    cudaStream_t native = nullptr;
    if (expect_equal(cudaStreamCreate(&native), cudaSuccess)) {
        sz_stream_t adopted = nullptr;
        if (expect_equal(sz_stream_adopt_cuda(runtime.selected.ordinal, native, &adopted), sz_success_k)) {
            call(native, adopted);
            sz_stream_free_cuda(adopted);
        }
        expect_equal(cudaStreamDestroy(native), cudaSuccess);
    }
    expect_equal(cudaSetDevice(caller), cudaSuccess);
}

/** Captures @p call through the adopted stream and replays it on the native queue. */
inline void check_graph_replay_(device_backend_t const &runtime, auto const &call) {
    with_adopted_queue_(runtime, [&](cudaStream_t native, sz_stream_t adopted) {
        cudaGraph_t graph = nullptr;
        if (!expect_equal(cudaStreamBeginCapture(native, cudaStreamCaptureModeThreadLocal), cudaSuccess)) return;
        sz_status_t const captured = call(adopted);
        if (!expect_equal(cudaStreamEndCapture(native, &graph), cudaSuccess)) return;
        std::size_t nodes_count = 0;
        if (expect_equal(captured, sz_success_k) &&
            expect_equal(cudaGraphGetNodes(graph, nullptr, &nodes_count), cudaSuccess) &&
            expect_true(nodes_count != 0)) {
            std::vector<cudaGraphNode_t> nodes(nodes_count);
            auto const allowed = [](cudaGraphNode_t node) {
                cudaGraphNodeType kind {};
                return expect_equal(cudaGraphNodeGetType(node, &kind), cudaSuccess) &&
                       expect_true(kind == cudaGraphNodeTypeKernel || kind == cudaGraphNodeTypeMemset);
            };
            cudaGraphExec_t executable = nullptr;
            if (expect_equal(cudaGraphGetNodes(graph, nodes.data(), &nodes_count), cudaSuccess) &&
                std::all_of(nodes.begin(), nodes.end(), allowed) &&
                expect_equal(cudaGraphInstantiate(&executable, graph, 0), cudaSuccess)) {
                expect_equal(cudaGraphLaunch(executable, native), cudaSuccess);
                join_(runtime, adopted);
                expect_equal(cudaGraphExecDestroy(executable), cudaSuccess);
            }
        }
        expect_equal(cudaGraphDestroy(graph), cudaSuccess);
    });
}

/** Whether @p pointer is plain device memory, neither unified nor host pages. */
inline bool device_only_(void const *pointer) {
    cudaPointerAttributes attributes {};
    return cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess && attributes.type == cudaMemoryTypeDevice;
}

#endif // STRINGZILLA_ARCH_CUDA_

#if STRINGZILLA_ARCH_ROCM_

/** Runs @p call on a caller-owned HIP queue, passing its adopted stream beside it. */
inline void with_adopted_queue_(device_backend_t const &runtime, auto const &call) {
    int caller = 0;
    if (!expect_equal(hipGetDevice(&caller), hipSuccess)) return;
    if (!expect_equal(hipSetDevice((int)runtime.selected.ordinal), hipSuccess)) return;
    hipStream_t native = nullptr;
    if (expect_equal(hipStreamCreate(&native), hipSuccess)) {
        sz_stream_t adopted = nullptr;
        if (expect_equal(sz_stream_adopt_rocm(runtime.selected.ordinal, native, &adopted), sz_success_k)) {
            call(native, adopted);
            sz_stream_free_rocm(adopted);
        }
        expect_equal(hipStreamDestroy(native), hipSuccess);
    }
    expect_equal(hipSetDevice(caller), hipSuccess);
}

/** Captures @p call through the adopted stream and replays it on the native queue. */
inline void check_graph_replay_(device_backend_t const &runtime, auto const &call) {
    with_adopted_queue_(runtime, [&](hipStream_t native, sz_stream_t adopted) {
        hipGraph_t graph = nullptr;
        if (!expect_equal(hipStreamBeginCapture(native, hipStreamCaptureModeThreadLocal), hipSuccess)) return;
        sz_status_t const captured = call(adopted);
        if (!expect_equal(hipStreamEndCapture(native, &graph), hipSuccess)) return;
        std::size_t nodes_count = 0;
        if (expect_equal(captured, sz_success_k) &&
            expect_equal(hipGraphGetNodes(graph, nullptr, &nodes_count), hipSuccess) && expect_true(nodes_count != 0)) {
            std::vector<hipGraphNode_t> nodes(nodes_count);
            auto const allowed = [](hipGraphNode_t node) {
                hipGraphNodeType kind {};
                return expect_equal(hipGraphNodeGetType(node, &kind), hipSuccess) &&
                       expect_true(kind == hipGraphNodeTypeKernel || kind == hipGraphNodeTypeMemset);
            };
            hipGraphExec_t executable = nullptr;
            if (expect_equal(hipGraphGetNodes(graph, nodes.data(), &nodes_count), hipSuccess) &&
                std::all_of(nodes.begin(), nodes.end(), allowed) &&
                expect_equal(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), hipSuccess)) {
                expect_equal(hipGraphLaunch(executable, native), hipSuccess);
                join_(runtime, adopted);
                expect_equal(hipGraphExecDestroy(executable), hipSuccess);
            }
        }
        expect_equal(hipGraphDestroy(graph), hipSuccess);
    });
}

/** Whether @p pointer is plain device memory, neither unified nor host pages. */
inline bool device_only_(void const *pointer) {
    hipPointerAttribute_t attributes {};
    return hipPointerGetAttributes(&attributes, pointer) == hipSuccess && !attributes.isManaged &&
           attributes.type == hipMemoryTypeDevice;
}

#endif // STRINGZILLA_ARCH_ROCM_

#if STRINGZILLA_ARCH_CUDA_

/** Warmed rounds of one engine with short and long queries, from two threads on two streams, each
 *  in its own workspace, that allocate, wait and read back nothing. */
inline void check_levenshtein_device_warmed_(auto const &backend) {
    enum { count_k = 100 };
    sz_stream_t const queue = backend.runtime.stream;
    stream_t const second(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    std::vector<std::string> const queries {std::string(17000, 'a') + "b", "kitten", std::string(200, 'c')};
    std::vector<std::string> candidates(count_k);
    for (std::size_t index = 0; index != count_k; ++index)
        candidates[index] = index % 10 ? std::string(index % 33, 'a') : std::string(16384 + 37 * index, 'a');
    sz_strings_view_t const query_strings = strings_from_(queries);
    pinned_strings_t const staged = staged_(backend.runtime, candidates);
    sz_strings_view_t const tape = uploaded_(backend.runtime, staged.view().raw);
    sz_levenshtein_engine_t engine {};
    expect_equal(backend.levenshtein_init(&engine, &query_strings, sz_levenshtein_bytes_k, nullptr, queue),
                 sz_success_k);
    levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine, count_k),
        other_workspace(backend.runtime, backend.levenshtein_workspace, engine, count_k);
    pinned_vector<sz_size_t> distances = filled_vector(queries.size() * count_k, {},
                                                       pinned_allocator_<sz_size_t>(backend.runtime)),
                             other_distances = filled_vector(queries.size() * count_k, {},
                                                             pinned_allocator_<sz_size_t>(backend.runtime));
    auto const rounds = [&](std::size_t count, sz_stream_t stream, levenshtein_device_workspace_t const &own,
                            sz_size_t *output) {
        for (std::size_t round = 0; round != count; ++round)
            expect_equal(backend.levenshtein_distances(&engine, &tape, nullptr, nullptr, STRINGZILLA_SIZE_MAX, output,
                                                       count_k * sizeof(sz_size_t), own.block.get(), own.bytes, stream),
                         sz_success_k);
    };
    rounds(1, queue, workspace, distances.data());
    join_(backend.runtime, queue);
    rounds(1, second.handle, other_workspace, other_distances.data());
    join_(backend.runtime, queue), join_(backend.runtime, second.handle);
    std::size_t allocations = 0, waits = 0, readbacks = 0;
    {
        execution_tracer_t tracer;
        if (tracer.status != CUPTI_SUCCESS) fail_backend_(backend.name, "CUPTI cannot trace the warmed rounds");
        std::thread other([&] { rounds(3, second.handle, other_workspace, other_distances.data()); });
        rounds(3, queue, workspace, distances.data());
        other.join();
        allocations = tracer.allocations, waits = tracer.waits, readbacks = tracer.readbacks;
    }
    join_(backend.runtime, queue), join_(backend.runtime, second.handle);
    if (allocations + waits + readbacks)
        fail_backend_(backend.name, fmt::format("warmed rounds took {} allocations, {} waits, {} readbacks",
                                                allocations, waits, readbacks)
                                        .c_str());
    expect_true(std::equal(distances.begin(), distances.end(), other_distances.begin()));
    // An engine built with no allocator hands its kernels a copy in device memory.
    expect_true(device_only_(engine.tables.device));
    sz_levenshtein_engine_free(&engine, queue);
}

#endif // STRINGZILLA_ARCH_CUDA_

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

/** One distances call captured on a caller-owned queue, which holds kernels and memsets alone and
 *  replays to the distances a plain call writes. */
inline void check_levenshtein_device_replay_(auto const &backend) {
    enum { count_k = 100 };
    sz_stream_t const queue = backend.runtime.stream;
    std::vector<std::string> const queries {std::string(17000, 'a') + "b", "kitten", std::string(200, 'c')};
    std::vector<std::string> candidates(count_k);
    for (std::size_t index = 0; index != count_k; ++index)
        candidates[index] = index % 10 ? std::string(index % 33, 'a') : std::string(16384 + 37 * index, 'a');
    sz_strings_view_t const query_strings = strings_from_(queries);
    pinned_strings_t const staged = staged_(backend.runtime, candidates);
    sz_strings_view_t const tape = uploaded_(backend.runtime, staged.view().raw);
    sz_levenshtein_engine_t engine {};
    expect_equal(backend.levenshtein_init(&engine, &query_strings, sz_levenshtein_bytes_k, nullptr, queue),
                 sz_success_k);
    levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine, count_k);
    pinned_vector<sz_size_t> distances = filled_vector(queries.size() * count_k, {},
                                                       pinned_allocator_<sz_size_t>(backend.runtime)),
                             replayed = filled_vector(queries.size() * count_k, 7,
                                                      pinned_allocator_<sz_size_t>(backend.runtime));
    auto const distances_on = [&](sz_size_t *output, sz_stream_t stream) {
        return backend.levenshtein_distances(&engine, &tape, nullptr, nullptr, STRINGZILLA_SIZE_MAX, output,
                                             count_k * sizeof(sz_size_t), workspace.block.get(), workspace.bytes,
                                             stream);
    };
    expect_equal(distances_on(distances.data(), queue), sz_success_k);
    join_(backend.runtime, queue);
    check_graph_replay_(backend.runtime, [&](sz_stream_t adopted) { return distances_on(replayed.data(), adopted); });
    expect_true(std::equal(replayed.begin(), replayed.end(), distances.begin()));
    sz_levenshtein_engine_free(&engine, queue);
}

#endif

/** Two threads scoring on two queues of one device at once, each in its own workspace and joining
 *  only its own queue: encoders live per call, and the device's shared state is locked. */
inline void check_levenshtein_device_threads_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    stream_t const second(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    levenshtein_device_corpus_t corpus(backend.runtime, 3, 16385, 2, levenshtein_device_alphabet_t::bytes_k);
    sz_strings_view_t const queries = corpus.query_strings(), candidates = corpus.device;
    sz_levenshtein_engine_t engine {};
    expect_equal(backend.levenshtein_init(&engine, &queries, sz_levenshtein_bytes_k, nullptr, queue), sz_success_k);
    join_(backend.runtime, queue);
    std::vector<sz_size_t> expected(corpus.distances.size());
    levenshtein_serial_reference_(corpus, sz_levenshtein_bytes_k, expected);
    pinned_vector<sz_size_t> other_distances = filled_vector(corpus.distances.size(), STRINGZILLA_SIZE_MAX,
                                                             pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<sz_string_view_t> reversed_views = views_of_(corpus.pinned);
    std::reverse(reversed_views.begin(), reversed_views.end());
    pinned_strings_t const reversed_staged = staged_(backend.runtime, reversed_views);
    sz_strings_view_t const reversed = uploaded_(backend.runtime, reversed_staged.view().raw);
    std::vector<sz_size_t> reversed_expected = expected;
    for (std::size_t row = 0; row != corpus.queries.size(); ++row)
        std::reverse(reversed_expected.begin() + row * corpus.count(),
                     reversed_expected.begin() + (row + 1) * corpus.count());
    levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine,
                                                   corpus.count()),
        other_workspace(backend.runtime, backend.levenshtein_workspace, engine, corpus.count());
    join_(backend.runtime, queue);
    auto const round = [&](sz_stream_t stream, sz_strings_view_t const &inputs, sz_size_t *output,
                           std::vector<sz_size_t> const &reference, levenshtein_device_workspace_t const &own) {
        expect_equal(sz_levenshtein_distances(&engine, &inputs, nullptr, nullptr, STRINGZILLA_SIZE_MAX, output,
                                              corpus.count() * sizeof(sz_size_t), own.block.get(), own.bytes, stream),
                     sz_success_k);
        join_(backend.runtime, stream);
        if (!std::equal(reference.begin(), reference.end(), output))
            fail_backend_("dispatched", "concurrent scoring of one engine differs from serial");
    };
    std::thread other(
        [&] { round(second.handle, reversed, other_distances.data(), reversed_expected, other_workspace); });
    round(queue, candidates, corpus.distances.data(), expected, workspace);
    other.join();
    sz_levenshtein_engine_free(&engine, queue);
}

/** Releasing a queued input retains it until the stream finishes reading it: the pinned tape, as
 *  the arena's tapes are never released one by one. */
inline void check_levenshtein_device_deferred_free_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    levenshtein_device_corpus_t corpus(backend.runtime, 129, 1024, levenshtein_device_sweep_queries_k,
                                       levenshtein_device_alphabet_t::bytes_k);
    sz_strings_view_t const query_strings = corpus.query_strings();
    std::vector<sz_size_t> expected(corpus.distances.size());
    levenshtein_serial_reference_(corpus, sz_levenshtein_bytes_k, expected);
    sz_levenshtein_engine_t engine {};
    expect_equal(backend.levenshtein_init(&engine, &query_strings, sz_levenshtein_bytes_k, STRINGZILLA_NULL, queue),
                 sz_success_k);
    sz_strings_view_t const freed = corpus.pinned.view().raw;
    levenshtein_device_workspace_t const workspace(backend.runtime, backend.levenshtein_workspace, engine,
                                                   corpus.count());
    expect_equal(
        sz_levenshtein_distances(&engine, &freed, nullptr, nullptr, STRINGZILLA_SIZE_MAX, corpus.distances.data(),
                                 corpus.count() * sizeof(sz_size_t), workspace.block.get(), workspace.bytes, queue),
        sz_success_k);
    corpus.pinned = pinned_strings_t {};
    expect_equal(sz_stream_synchronize_best(backend.runtime.capabilities, queue), sz_success_k);
    for (std::size_t index = 0; index != expected.size(); ++index)
        if (corpus.distances[index] != expected[index])
            fail_backend_("dispatched", "a round whose tape was freed under it differs from serial");
    sz_levenshtein_engine_free(&engine, queue);
}

#pragma endregion Levenshtein Checks

#pragma region Ngrams Helpers

/** Scores @p candidates through @p backend in a device block of the smallest bytes its sizing verb
 *  reports for that many of them, null when it reports none. */
inline sz_status_t ngrams_device_overlapped_(auto const &backend, sz_ngrams_engine_t const *engine,
                                             sz_strings_view_t const *candidates, sz_f32_t radius, sz_f32_t *shares,
                                             sz_size_t shares_query_stride, sz_size_t shares_candidate_stride,
                                             sz_stream_t stream) {
    device_policy_allocator<char> const allocator(backend.runtime.device, stream);
    sz_workspace_t needed {};
    expect_equal(backend.ngrams_overlaps_workspace(engine, candidates->count, 0, &needed, stream), sz_success_k);
    expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
    sz_size_t const bytes = needed.device.smallest_bytes;
    std::unique_ptr<char, device_block_release_t> block;
    if (bytes) block = {allocator.allocate(bytes), {allocator, bytes}};
    return backend.ngrams_overlaps(engine, candidates, radius, shares, shares_query_stride, shares_candidate_stride,
                                   block.get(), bytes, stream);
}

/** Sketches @p texts through @p backend in a device block of the smallest bytes its sizing verb
 *  reports for that many of them at @p slots, null when it reports none. */
inline sz_status_t ngrams_device_sketched_(auto const &backend, sz_ngrams_engine_t const *engine,
                                           sz_strings_view_t const *texts, sz_size_t slots, sz_u8_t *sketches,
                                           sz_size_t sketches_stride, sz_stream_t stream) {
    device_policy_allocator<char> const allocator(backend.runtime.device, stream);
    sz_workspace_t needed {};
    expect_equal(backend.ngrams_sketches_workspace(engine, texts->count, 0, slots, &needed, stream), sz_success_k);
    expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
    sz_size_t const bytes = needed.device.smallest_bytes;
    std::unique_ptr<char, device_block_release_t> block;
    if (bytes) block = {allocator.allocate(bytes), {allocator, bytes}};
    return backend.ngrams_sketches(engine, texts, slots, sketches, sketches_stride, block.get(), bytes, stream);
}

/**
 *  @brief Candidates in a pinned tape and their device copy, and room for one round's counts.
 *
 *  The serial reference walks the pinned candidates and every device round reads their device
 *  copy. The queries stay plain host strings, because an engine's builder reads them on the host
 *  and no kernel ever sees them.
 */
struct ngrams_overlaps_corpus_t {

    /** The texts whose N-grams fill the tables. */
    std::vector<std::string> queries;

    /** The candidates, which the serial reference walks. */
    pinned_strings_t pinned;

    /** The candidates gathered on the device, which every device round reads. */
    sz_strings_view_t device {};

    /** @b [queries,candidates,widths] shares, written by whichever verb ran. */
    pinned_vector<sz_f32_t> shares;

    /** Host accessors, which is what an engine's builder calls. */
    sz_strings_view_t query_strings() const { return strings_from_(queries); }

    ngrams_overlaps_corpus_t(device_backend_t const &runtime, split_mix_generator_t &generator,
                             std::size_t queries_count, std::size_t count, std::size_t query_length,
                             std::size_t widths_count)
        : shares(filled_vector(queries_count * count * widths_count, {}, pinned_allocator_<sz_f32_t>(runtime))) {
        fill_queries_(generator, queries_count, query_length);
        std::vector<std::string> candidates(count);
        for (std::size_t index = 0; index != count; ++index) {
            candidates[index].resize(1 + (index * 37) % 900);
            randomize_string(generator, candidates[index]);
        }
        end_off_word_(candidates);
        stage_(runtime, candidates);
    }

    /** Candidates of @p lengths bytes, spliced from spans of the queries between runs of random
     *  bytes, so N-grams match across wherever a kernel cuts a candidate. */
    ngrams_overlaps_corpus_t(device_backend_t const &runtime, split_mix_generator_t &generator,
                             std::size_t queries_count, std::vector<std::size_t> const &lengths,
                             std::size_t query_length, std::size_t widths_count)
        : shares(
              filled_vector(queries_count * lengths.size() * widths_count, {}, pinned_allocator_<sz_f32_t>(runtime))) {
        fill_queries_(generator, queries_count, query_length);
        std::size_t total = 0;
        for (std::size_t const length : lengths) total += length;
        std::string arena(total, '\0');
        randomize_string(generator, arena);
        for (std::size_t at = 0; at < total;) {
            std::string const &query = queries[generator() % queries.size()];
            std::size_t const span = min_of(min_of((std::size_t)(1 + generator() % 128), query.size()), total - at);
            std::size_t const from = generator() % (query.size() - span + 1);
            std::copy(query.begin() + (std::ptrdiff_t)from, query.begin() + (std::ptrdiff_t)(from + span),
                      arena.begin() + (std::ptrdiff_t)at);
            at += span + generator() % 9;
        }
        std::vector<std::string> candidates(lengths.size());
        for (std::size_t index = 0, written = 0; index != lengths.size(); written += lengths[index++])
            candidates[index] = arena.substr(written, lengths[index]);
        stage_(runtime, candidates);
    }

    /** Draws the query texts, each a different length below @p query_length. */
    void fill_queries_(split_mix_generator_t &generator, std::size_t queries_count, std::size_t query_length) {
        for (std::size_t index = 0; index != queries_count; ++index) {
            std::string text(query_length ? query_length - index % query_length : 0, '\0');
            randomize_string(generator, text);
            queries.push_back(text);
        }
    }

    /** Stages @p candidates in the pinned tape and gathers the device copy from it. */
    void stage_(device_backend_t const &runtime, std::vector<std::string> const &candidates) {
        pinned = staged_(runtime, candidates);
        device = uploaded_(runtime, pinned.view().raw);
    }

    std::size_t candidate_stride() const noexcept {
        return shares.size() / (queries.size() * pinned.size()) * sizeof(sz_f32_t);
    }
    std::size_t query_stride() const noexcept { return pinned.size() * candidate_stride(); }
};

/** The serial backend's answers for the same corpus, read off the pinned tape the device copied,
 *  into @p expected, one per share the corpus holds. */
inline void ngrams_overlaps_serial_reference_(ngrams_overlaps_corpus_t const &corpus, std::span<sz_size_t const> widths,
                                              sz_f32_t radius, std::span<sz_f32_t> expected) {
    sz_strings_view_t const query_strings = corpus.query_strings();
    handle_checked_heap_t heap;
    sz_ngrams_engine_t engine {};
    expect_equal(sz_ngrams_engine_init_serial(&engine, &query_strings, widths.data(), widths.size(), 0, &heap.allocator,
                                              nullptr),
                 sz_success_k);
    std::memset(expected.data(), 0xFF, expected.size_bytes());
    sz_strings_view_t const candidates = corpus.pinned.view().raw;
    expect_equal(ngrams_overlapped_(ngrams_serial_, &engine, &candidates, radius, expected.data(),
                                    corpus.query_stride(), corpus.candidate_stride()),
                 sz_success_k);
    sz_ngrams_engine_free(&engine, nullptr);
    expect_equal(heap.live_allocations, 0);
}

#pragma endregion Ngrams Helpers

#pragma region Ngrams Overlaps Checks

/** One backend's shares against serial's, bit for bit, on a corpus that never leaves the device,
 *  unbounded and at radii that keep every pair, some, and only identical ones. */
inline void check_ngrams_overlaps_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    std::array<sz_size_t, 3> const widths {4, 6, 8};
    std::vector<sz_f32_t> expected;

    for (std::size_t queries_count : {1u, 3u})
        for (std::size_t count : {1u, 129u, 4096u})
            for (std::size_t query_length : {12u, 777u}) {
                ngrams_overlaps_corpus_t corpus(backend.runtime, generator, queries_count, count, query_length,
                                                widths.size());
                sz_strings_view_t const query_strings = corpus.query_strings();
                sz_ngrams_engine_t engine {};
                if (backend.ngrams_init(&engine, &query_strings, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                                        backend.runtime.stream) != sz_success_k)
                    fail_backend_(backend.name, "a device engine was refused for a well-formed batch");
                sz_strings_view_t const candidates = corpus.device;
                expected.resize(corpus.shares.size());
                for (sz_f32_t const radius : {1.0f, 0.0f, 0.5f}) {
                    ngrams_overlaps_serial_reference_(corpus, widths, radius, expected);
                    if (ngrams_device_overlapped_(backend, &engine, &candidates, radius, corpus.shares.data(),
                                                  corpus.query_stride(), corpus.candidate_stride(),
                                                  backend.runtime.stream) != sz_success_k)
                        fail_backend_(backend.name, "a device-resident batch was refused");
                    join_(backend.runtime, backend.runtime.stream);
                    if (std::memcmp(corpus.shares.data(), expected.data(), expected.size() * sizeof(sz_f32_t)) != 0)
                        fail_backend_(backend.name, "a share differs from serial");
                }
                sz_ngrams_engine_free(&engine, backend.runtime.stream);
            }
}

/** Skewed batches against serial, at narrow widths and at widths past 32 bytes, which most of the
 *  lone-long batch's candidates are too short to hold. */
inline void check_ngrams_overlaps_device_skewed_(split_mix_generator_t &generator, auto const &backend) {
    std::array<sz_size_t, 4> const widths {3, 8, 33, 100};
    std::vector<sz_f32_t> expected;
    for (device_skew_t const skew : {device_skew_t::lone_long_k, device_skew_t::log_uniform_k}) {
        std::vector<std::size_t> const lengths = device_skewed_lengths_(generator, skew);
        ngrams_overlaps_corpus_t corpus(backend.runtime, generator, 2, lengths, 777, widths.size());
        sz_strings_view_t const query_strings = corpus.query_strings();
        expected.resize(corpus.shares.size());
        ngrams_overlaps_serial_reference_(corpus, widths, 1.0f, expected);
        // The lone-long batch carries more candidates than Metal's default round budget.
        sz_ngrams_engine_t engine {};
        if (backend.ngrams_init(&engine, &query_strings, widths.data(), widths.size(), lengths.size(), STRINGZILLA_NULL,
                                backend.runtime.stream) != sz_success_k)
            fail_backend_(backend.name, "a device engine was refused for a well-formed batch");
        sz_strings_view_t const candidates = corpus.device;
        if (ngrams_device_overlapped_(backend, &engine, &candidates, 1.0f, corpus.shares.data(), corpus.query_stride(),
                                      corpus.candidate_stride(), backend.runtime.stream) != sz_success_k)
            fail_backend_(backend.name, "a skewed batch was refused");
        join_(backend.runtime, backend.runtime.stream);
        sz_ngrams_engine_free(&engine, backend.runtime.stream);
        if (std::memcmp(corpus.shares.data(), expected.data(), expected.size() * sizeof(sz_f32_t)) != 0)
            fail_backend_(backend.name, "a skewed batch's share differs from serial");
    }
}

/** One backend refusing host memory no kernel can address, rather than reading a bad pointer. */
inline void check_ngrams_overlaps_device_memory_safety_(split_mix_generator_t &generator, auto const &backend) {
    std::array<sz_size_t, 2> const widths {4, 6};
    ngrams_overlaps_corpus_t corpus(backend.runtime, generator, 1, 8, 333, widths.size());
    sz_f32_t const unwritten = std::numeric_limits<sz_f32_t>::quiet_NaN();
    std::fill(corpus.shares.begin(), corpus.shares.end(), unwritten);
    sz_strings_view_t const query_strings = corpus.query_strings();
    sz_ngrams_engine_t engine {};
    if (backend.ngrams_init(&engine, &query_strings, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                            backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a device engine was refused for a well-formed batch");

    // The corpus's own tapes live in pinned and device memory, so host strings need plain storage.
    std::string text(64, '\0');
    randomize_string(generator, text);
    std::array<sz_string_view_t, 1> const host_views {sz_string_view_t {text.data(), text.size()}};
    sz_strings_view_t host_candidates {};
    sz_strings_from_string_views(host_views.data(), host_views.size(), &host_candidates);

    std::vector<sz_f32_t> host_shares(corpus.shares.size(), unwritten);
    sz_strings_view_t const candidates = corpus.device;
    if (ngrams_device_overlapped_(backend, &engine, &candidates, 1.0f, host_shares.data(), corpus.query_stride(),
                                  corpus.candidate_stride(), backend.runtime.stream) != sz_device_memory_mismatch_k)
        fail_backend_(backend.name, "host shares were not refused");
    if (ngrams_device_overlapped_(backend, &engine, &host_candidates, 1.0f, corpus.shares.data(), corpus.query_stride(),
                                  corpus.candidate_stride(), backend.runtime.stream) != sz_device_memory_mismatch_k)
        fail_backend_(backend.name, "host-resident candidates were not refused");
    // An accessor is host code, so it is refused even over bytes the device reaches.
    std::vector<sz_string_view_t> const resident_views = views_of_(corpus.pinned);
    sz_strings_view_t const resident_accessor = strings_from_(resident_views);
    expect_equal(ngrams_device_overlapped_(backend, &engine, &resident_accessor, 1.0f, corpus.shares.data(),
                                           corpus.query_stride(), corpus.candidate_stride(), backend.runtime.stream),
                 sz_device_memory_mismatch_k);
    join_(backend.runtime, backend.runtime.stream);
    for (sz_f32_t const &untouched : corpus.shares)
        expect_equal(std::memcmp(&untouched, &unwritten, sizeof(unwritten)), 0);
    for (sz_f32_t const &untouched : host_shares)
        if (std::memcmp(&untouched, &unwritten, sizeof(unwritten)) != 0)
            fail_backend_(backend.name, "a refused call still wrote a share");
    sz_ngrams_engine_free(&engine, backend.runtime.stream);
}

/** Known answers past 32 bytes, at a text's own length and one past it, over more widths than a
 *  Metal walk rolls together: a text holds every window of its own and of its first half. */
inline void check_ngrams_overlaps_device_width_safety_(split_mix_generator_t &generator, auto const &backend) {
    std::array<sz_size_t, 17> const widths {1, 2, 3, 5, 8, 13, 21, 31, 32, 33, 64, 100, 128, 129, 200, 256, 257};

    // Both candidates are the query's own bytes, whole and halved.
    ngrams_overlaps_corpus_t corpus(backend.runtime, generator, 1, 2, 256, widths.size());
    sz_strings_view_t const query_strings = corpus.query_strings();
    std::string const &query = corpus.queries.front();
    std::vector<std::string> const candidates {query, query.substr(0, query.size() / 2)};
    corpus.stage_(backend.runtime, candidates);

    sz_ngrams_engine_t engine {};
    if (backend.ngrams_init(&engine, &query_strings, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                            backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a device engine refused widths the host takes");
    sz_strings_view_t const itself_strings = corpus.device;
    if (ngrams_device_overlapped_(backend, &engine, &itself_strings, 1.0f, corpus.shares.data(), corpus.query_stride(),
                                  corpus.candidate_stride(), backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a device-resident batch was refused");
    join_(backend.runtime, backend.runtime.stream);
    sz_ngrams_engine_free(&engine, backend.runtime.stream);
    for (std::size_t candidate = 0; candidate != 2; ++candidate)
        for (std::size_t index = 0; index != widths.size(); ++index)
            if (corpus.shares[candidate * widths.size() + index] !=
                ngrams_reference_overlap_(query, candidates[candidate], widths[index]))
                fail_backend_(backend.name, "a text and its half do not overlap it as the oracle says");
}

/** Widths past every query, as @c ngrams_past_query_case_ lays them out, count as the oracle says:
 *  a window opening on zero bytes at such a width matches nothing. */
inline void check_ngrams_overlaps_device_past_query_(split_mix_generator_t &generator, auto const &backend) {
    ngrams_case_t const past_query = ngrams_past_query_case_();
    std::vector<sz_size_t> const widths(past_query.widths.begin(), past_query.widths.end());
    ngrams_overlaps_corpus_t corpus(backend.runtime, generator, past_query.queries.size(), past_query.candidates.size(),
                                    1, widths.size());
    corpus.queries = past_query.queries;
    corpus.stage_(backend.runtime, past_query.candidates);
    sz_strings_view_t const query_strings = corpus.query_strings();
    sz_ngrams_engine_t engine {};
    if (backend.ngrams_init(&engine, &query_strings, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                            backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a device engine refused widths the host takes");
    if (ngrams_device_overlapped_(backend, &engine, &corpus.device, 1.0f, corpus.shares.data(), corpus.query_stride(),
                                  corpus.candidate_stride(), backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a device-resident batch was refused");
    join_(backend.runtime, backend.runtime.stream);
    sz_ngrams_engine_free(&engine, backend.runtime.stream);
    for (std::size_t query = 0; query != corpus.queries.size(); ++query)
        for (std::size_t candidate = 0; candidate != past_query.candidates.size(); ++candidate)
            for (std::size_t index = 0; index != widths.size(); ++index)
                if (corpus.shares[(query * past_query.candidates.size() + candidate) * widths.size() + index] !=
                    ngrams_reference_overlap_(corpus.queries[query], past_query.candidates[candidate], widths[index]))
                    fail_backend_(backend.name, "a width past the query counted a window");
}

/** Two streams score one prepared engine and produce the same answers after synchronization. */
inline void check_ngrams_overlaps_device_streams_(split_mix_generator_t &generator, auto const &backend) {
    std::array<sz_size_t, 3> const widths {4, 6, 8};
    ngrams_overlaps_corpus_t corpus(backend.runtime, generator, 8, 4096, 777, widths.size());
    sz_strings_view_t const query_strings = corpus.query_strings();
    std::vector<sz_f32_t> expected(corpus.shares.size());
    ngrams_overlaps_serial_reference_(corpus, widths, 1.0f, expected);
    pinned_vector<sz_f32_t> second = filled_vector(corpus.shares.size(), -1.0f,
                                                   pinned_allocator_<sz_f32_t>(backend.runtime));
    stream_t const first_stream(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    stream_t const second_stream(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);

    sz_ngrams_engine_t engine {};
    expect_equal(backend.ngrams_init(&engine, &query_strings, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                                     backend.runtime.stream),
                 sz_success_k);
    sz_strings_view_t const candidates = corpus.device;
    // A device round keeps nothing outside shared memory, so both streams share one null workspace.
    sz_workspace_t needed {{STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX},
                           {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX}};
    expect_equal(sz_ngrams_overlaps_workspace(&engine, candidates.count, 0, &needed, first_stream.handle),
                 sz_success_k);
    expect_true(needed.device.fastest_bytes == 0 && needed.device.smallest_bytes == 0 &&
                needed.device.bytes_per_slot == 0);
    sz_size_t const workspace_bytes = needed.device.smallest_bytes;
    expect_equal(sz_ngrams_overlaps(&engine, &candidates, 1.0f, corpus.shares.data(), corpus.query_stride(),
                                    corpus.candidate_stride(), nullptr, workspace_bytes, first_stream.handle),
                 sz_success_k);
    expect_equal(sz_ngrams_overlaps(&engine, &candidates, 1.0f, second.data(), corpus.query_stride(),
                                    corpus.candidate_stride(), nullptr, workspace_bytes, second_stream.handle),
                 sz_success_k);
    join_(backend.runtime, first_stream.handle);
    join_(backend.runtime, second_stream.handle);
    // Finite shares within one adjacent f32 of serial's, which lies in [0, 1].
    auto const same_share = [](sz_f32_t share, sz_f32_t reference) {
        return std::isfinite(share) && share >= std::nextafter(reference, 0.0f) &&
               share <= std::nextafter(reference, 1.0f);
    };
#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
    pinned_vector<sz_f32_t> replayed = filled_vector(corpus.shares.size(), -1.0f,
                                                     pinned_allocator_<sz_f32_t>(backend.runtime));
    check_graph_replay_(backend.runtime, [&](sz_stream_t adopted) {
        return sz_ngrams_overlaps(&engine, &candidates, 1.0f, replayed.data(), corpus.query_stride(),
                                  corpus.candidate_stride(), nullptr, workspace_bytes, adopted);
    });
    if (!std::equal(replayed.begin(), replayed.end(), expected.begin(), same_share))
        fail_backend_("dispatched", "a replayed overlaps graph disagreed with serial");
#endif
    sz_ngrams_engine_free(&engine, backend.runtime.stream);
    if (!std::equal(corpus.shares.begin(), corpus.shares.end(), expected.begin(), same_share) ||
        !std::equal(second.begin(), second.end(), expected.begin(), same_share))
        fail_backend_("dispatched", "two streams scoring one engine disagreed with serial");
}

#pragma endregion Ngrams Overlaps Checks

#pragma region Ngrams Sketches Checks

/** Texts of mixed alphabets for a device round, in a pinned tape the serial reference walks and in
 *  the device's own copy, with room for sketches of @c slots bytes, @c stride bytes apart. */
struct ngrams_sketches_corpus_t {

    /** The texts, which the serial reference walks. */
    pinned_strings_t pinned;

    /** The texts gathered on the device, which every device round reads. */
    sz_strings_view_t device {};

    /** One sketch per text, over a fill of 0x55. */
    pinned_vector<sz_u8_t> sketches;

    /** Bytes of one sketch. */
    std::size_t slots;

    /** Bytes from one sketch to the next, three past the slots. */
    std::size_t stride;

    ngrams_sketches_corpus_t(device_backend_t const &runtime, split_mix_generator_t &generator,
                             std::vector<std::size_t> const &lengths, std::size_t slots = 512)
        : sketches(filled_vector(lengths.size() * (slots + 3), 0x55, pinned_allocator_<sz_u8_t>(runtime))),
          slots(slots), stride(slots + 3) {
        std::vector<std::string> texts(lengths.size());
        for (std::size_t index = 0; index != lengths.size(); ++index) {
            if (index % 3 == 0) texts[index].resize(lengths[index]), randomize_string(generator, texts[index]);
            else if (index % 3 == 1) texts[index] = random_string(generator, lengths[index], "ab");
            else texts[index] = random_string(generator, lengths[index], alphabet_characters("aZéЖ€𝄞"));
        }
        end_off_word_(texts);
        pinned = staged_(runtime, texts);
        device = uploaded_(runtime, pinned.view().raw);
    }

    /** The serial kernels' sketches of the pinned texts at @p widths, laid out as the device's. */
    std::vector<sz_u8_t> serial_reference(std::vector<sz_size_t> const &widths) const {
        handle_checked_heap_t heap;
        sz_ngrams_engine_t engine {};
        expect_equal(
            sz_ngrams_engine_init_serial(&engine, nullptr, widths.data(), widths.size(), 0, &heap.allocator, nullptr),
            sz_success_k);
        std::vector<sz_u8_t> expected(sketches.size(), 0x55);
        sz_strings_view_t const texts = pinned.view().raw;
        expect_equal(ngrams_sketched_(ngrams_serial_, &engine, &texts, slots, expected.data(), stride), sz_success_k);
        sz_ngrams_engine_free(&engine, nullptr);
        expect_equal(heap.live_allocations, 0);
        return expected;
    }
};

/** Text lengths of the sketch rounds: one per text, every one short of a warp's words to several
 *  times them. */
inline std::vector<std::size_t> ngrams_sketches_lengths_(std::size_t count) {
    std::vector<std::size_t> lengths(count);
    for (std::size_t index = 0; index != count; ++index) lengths[index] = (index * 37) % 211;
    return lengths;
}

/** One backend's sketches of @p corpus at @p widths against serial's, every byte of the strided
 *  output included, so a lane writing past its slots shows. */
inline void check_ngrams_sketches_device_round_(auto const &backend, ngrams_sketches_corpus_t &corpus,
                                                std::vector<sz_size_t> const &widths) {
    std::vector<sz_u8_t> const expected = corpus.serial_reference(widths);
    sz_ngrams_engine_t engine {};
    if (backend.ngrams_init(&engine, nullptr, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                            backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a sketching engine was refused for well-formed widths");
    if (ngrams_device_sketched_(backend, &engine, &corpus.device, corpus.slots, corpus.sketches.data(), corpus.stride,
                                backend.runtime.stream) != sz_success_k)
        fail_backend_(backend.name, "a device-resident batch was refused");
    join_(backend.runtime, backend.runtime.stream);
    sz_ngrams_engine_free(&engine, backend.runtime.stream);
    if (!std::equal(expected.begin(), expected.end(), corpus.sketches.begin()))
        fail_backend_(backend.name, "a sketch differs from serial");
}

/** One backend's sketches against serial's, of texts that never leave the device, at one width and
 *  at many, in batches of one warp, of several and of many blocks, at slot counts inside one lane's
 *  share, across lanes and past a warp's 32 a pass, and over skewed batches whose long texts spread
 *  their N-grams over every lane. */
inline void check_ngrams_sketches_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    for (std::vector<sz_size_t> const &widths : std::vector<std::vector<sz_size_t>> {{5, 8}, {1}, {3, 70, 7, 2}})
        for (std::size_t count : {1u, 129u, 1000u}) {
            ngrams_sketches_corpus_t corpus(backend.runtime, generator, ngrams_sketches_lengths_(count));
            check_ngrams_sketches_device_round_(backend, corpus, widths);
        }
    for (std::size_t slots : {1u, 3u, 4u, 17u, 64u, 513u, 1024u}) {
        ngrams_sketches_corpus_t corpus(backend.runtime, generator, ngrams_sketches_lengths_(129), slots);
        check_ngrams_sketches_device_round_(backend, corpus, {3, 70, 7, 2});
    }
    ngrams_sketches_corpus_t skewed(backend.runtime, generator,
                                    device_skewed_lengths_(generator, device_skew_t::log_uniform_k), 513);
    check_ngrams_sketches_device_round_(backend, skewed, {5, 8, 33});
}

/** One backend refusing host memory no kernel can address, a stride under the slots, no slots,
 *  ranks past what the device holds per text and widths it cannot take, rather than reading a bad
 *  pointer or writing one sketch into its neighbour's. */
inline void check_ngrams_sketches_device_memory_safety_(split_mix_generator_t &generator, auto const &backend) {
    ngrams_sketches_corpus_t corpus(backend.runtime, generator, ngrams_sketches_lengths_(8));
    std::vector<sz_size_t> const widths = {5, 8}, many(sz_ngrams_widths_max_k + 1, 3), zero = {3, 0};
    sz_ngrams_engine_t engine {};
    expect_equal(backend.ngrams_init(&engine, nullptr, widths.data(), widths.size(), 0, STRINGZILLA_NULL,
                                     backend.runtime.stream),
                 sz_success_k);

    std::vector<sz_u8_t> host_sketches(corpus.sketches.size(), 0x55);
    if (ngrams_device_sketched_(backend, &engine, &corpus.device, corpus.slots, host_sketches.data(), corpus.stride,
                                backend.runtime.stream) != sz_device_memory_mismatch_k)
        fail_backend_(backend.name, "host sketches were not refused");
    // An accessor is host code, so it is refused even over bytes the device reaches.
    std::vector<sz_string_view_t> const resident_views = views_of_(corpus.pinned);
    sz_strings_view_t const resident_accessor = strings_from_(resident_views);
    if (ngrams_device_sketched_(backend, &engine, &resident_accessor, corpus.slots, corpus.sketches.data(),
                                corpus.stride, backend.runtime.stream) != sz_device_memory_mismatch_k)
        fail_backend_(backend.name, "an accessor over the texts was not refused");
    if (ngrams_device_sketched_(backend, &engine, &corpus.device, 0, corpus.sketches.data(), corpus.stride,
                                backend.runtime.stream) != sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "a sketch of no slots was not refused");
    if (ngrams_device_sketched_(backend, &engine, &corpus.device, corpus.slots, corpus.sketches.data(),
                                corpus.slots - 1, backend.runtime.stream) != sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "a stride under the slots was not refused");
    // No device holds a gibibyte of ranks per text on chip.
    sz_size_t const vast = (sz_size_t)1 << 28;
    if (ngrams_device_sketched_(backend, &engine, &corpus.device, vast, corpus.sketches.data(), vast,
                                backend.runtime.stream) != sz_unexpected_dimensions_k)
        fail_backend_(backend.name, "ranks past the device's per-text memory were not refused");
    sz_ngrams_engine_free(&engine, backend.runtime.stream);
    for (std::vector<sz_size_t> const *refused : {&many, &zero}) {
        sz_ngrams_engine_t narrow {};
        if (backend.ngrams_init(&narrow, nullptr, refused->data(), refused->size(), 0, STRINGZILLA_NULL,
                                backend.runtime.stream) != sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "widths past the bound or of zero were not refused");
    }
    join_(backend.runtime, backend.runtime.stream);
    for (sz_u8_t const untouched : corpus.sketches) expect_equal(untouched, 0x55);
    for (sz_u8_t const untouched : host_sketches)
        if (untouched != 0x55) fail_backend_(backend.name, "a refused call still wrote a sketch");
}

#pragma endregion Ngrams Sketches Checks

#pragma region Substrings Helpers

/** Haystacks in a pinned tape, which the serial oracle walks, and their device copy, which every
 *  device verb reads. */
struct device_corpus_t {

    /** The haystacks, which the serial oracle walks. */
    pinned_strings_t pinned;

    /** The haystacks gathered on the device, which every device verb reads. */
    sz_strings_view_t device {};

    device_corpus_t(device_backend_t const &runtime, std::vector<std::string> const &haystacks)
        : pinned(staged_(runtime, haystacks)), device(uploaded_(runtime, pinned.view().raw)) {}
};

/**
 *  @brief One vocabulary compiled twice under one policy: for the host and for @c stream 's device.
 *
 *  The policy sizes the workspace, so it belongs to the engine rather than to a call, and comparing
 *  two tiers under one policy means holding two engines rather than one object read two ways.
 */
struct substrings_device_engines_t {

    /** What the serial oracle's engine is built from. */
    handle_checked_heap_t heap;

    /** The serial oracle's engine, in plain host memory. */
    sz_substrings_engine_t host {};

    /** The device's engine, in pinned memory, as the host builds the vocabulary in place. */
    sz_substrings_engine_t device {};
    sz_stream_t stream;

    substrings_device_engines_t(pinned_strings_t const &vocabulary, sz_case_sensitivity_t sensitivity,
                                sz_substrings_overlap_policy_t policy, auto const &backend,
                                sz_size_t matches_budget = 0)
        : stream(backend.runtime.stream) {
        sz_strings_view_t const needles = vocabulary.view().raw;
        expect_equal(
            sz_substrings_engine_init(&host, &needles, sensitivity, policy, STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0,
                                      0, &heap.allocator, sz_cap_cpus_k, nullptr),
            sz_success_k);
        expect_equal(
            backend.substrings_init(&device, &needles, sensitivity, policy, STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO,
                                    matches_budget, 0, nullptr, backend.runtime.stream),
            sz_success_k);
    }
    substrings_device_engines_t(substrings_device_engines_t const &) = delete;
    substrings_device_engines_t &operator=(substrings_device_engines_t const &) = delete;
    ~substrings_device_engines_t() noexcept { reset(); }
    void reset() noexcept {
        sz_substrings_engine_free(&device, stream);
        sz_substrings_engine_free(&host, nullptr);
    }
};

/** A device block of the smallest bytes @p sizing reports for @p engine 's rounds over up to
 *  @p count haystacks, and a pinned overflow word the host reads after a join. */
struct substrings_device_workspace_t {
    sz_size_t bytes = 0;
    std::unique_ptr<char, device_block_release_t> block;
    pinned_vector<sz_size_t> overflow;

    substrings_device_workspace_t(device_backend_t const &runtime, sz_kernel_substrings_workspace_t sizing,
                                  sz_substrings_engine_t const &engine, sz_size_t count)
        : overflow(filled_vector(1, STRINGZILLA_SIZE_MAX, pinned_allocator_<sz_size_t>(runtime))) {
        device_policy_allocator<char> const allocator(runtime.device, runtime.stream);
        sz_workspace_t needed {};
        expect_equal(sizing(&engine, count, 0, &needed, runtime.stream), sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        bytes = needed.device.smallest_bytes;
        if (bytes) block = {allocator.allocate(bytes), {allocator, bytes}};
    }
};

/** One match, ordered so two backends' reports compare as sequences rather than as multisets. */
struct substrings_device_case_t {

    /** Which haystack of the collection this match was found in. */
    sz_size_t haystack_index {};

    /** Which needle of the vocabulary matched. */
    sz_size_t needle_index {};

    /** Where the match starts inside that haystack. */
    sz_size_t byte_offset {};

    /** Haystack bytes the match spans. */
    sz_size_t byte_length {};

    bool operator==(substrings_device_case_t const &other) const noexcept {
        return haystack_index == other.haystack_index && needle_index == other.needle_index &&
               byte_offset == other.byte_offset && byte_length == other.byte_length;
    }
    bool operator<(substrings_device_case_t const &other) const noexcept {
        if (haystack_index != other.haystack_index) return haystack_index < other.haystack_index;
        if (byte_offset != other.byte_offset) return byte_offset < other.byte_offset;
        if (byte_length != other.byte_length) return byte_length < other.byte_length;
        return needle_index < other.needle_index;
    }
};

/** Sorts one verb's match array into the shape two backends compare position by position. */
inline std::vector<substrings_device_case_t> substrings_device_matches_sorted_(sz_match_t const *matches,
                                                                               sz_size_t count) {
    std::vector<substrings_device_case_t> reported(count);
    for (std::size_t index = 0; index != count; ++index)
        reported[index] = {matches[index].haystack_index, matches[index].needle_index, matches[index].byte_offset,
                           matches[index].byte_length};
    std::sort(reported.begin(), reported.end());
    return reported;
}

/** Every match the host engine reports, sized from the last boundary its own sizing call leaves. */
inline std::vector<substrings_device_case_t> substrings_device_matches_host_(sz_substrings_engine_t *engine,
                                                                             sz_strings_view_t const *haystacks) {
    substrings_workspace_t workspace(sz_substrings_workspace, *engine, haystacks->count);
    std::vector<sz_size_t> offsets(haystacks->count + 1, 0);
    expect_equal(sz_substrings_search(engine, haystacks, nullptr, 0, offsets.data(), &workspace.overflow,
                                      workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    std::vector<sz_match_t> matches(offsets[haystacks->count]);
    expect_equal(sz_substrings_search(engine, haystacks, matches.data(), matches.size(), offsets.data(),
                                      &workspace.overflow, workspace.data(), workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(workspace.overflow, 0);
    return substrings_device_matches_sorted_(matches.data(), matches.size());
}

/**
 *  @brief Every match the device tier reports, joined per call since no verb joins for the caller.
 *
 *  A capacity of none and one between none and the total each sit beside the full one, and the
 *  partial call must write exactly the full call's leading matches.
 */
inline std::vector<substrings_device_case_t> device_matches_(auto const &backend, sz_substrings_engine_t *engine,
                                                             sz_strings_view_t const *haystacks,
                                                             substrings_device_workspace_t &workspace) {
    pinned_vector<sz_size_t> offsets = filled_vector(haystacks->count + 1, 0,
                                                     pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.substrings_search(engine, haystacks, nullptr, 0, offsets.data(), workspace.overflow.data(),
                                           workspace.block.get(), workspace.bytes, backend.runtime.stream),
                 sz_success_k);
    join_(backend.runtime, backend.runtime.stream);
    expect_equal(workspace.overflow[0], 0);
    sz_size_t const total = offsets[haystacks->count];

    pinned_vector<sz_match_t> matches = filled_vector(total, {}, pinned_allocator_<sz_match_t>(backend.runtime));
    expect_equal(backend.substrings_search(engine, haystacks, matches.data(), matches.size(), offsets.data(),
                                           workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                           backend.runtime.stream),
                 sz_success_k);
    join_(backend.runtime, backend.runtime.stream);
    expect_true(offsets[haystacks->count] == total && workspace.overflow[0] == 0);

    if (total > 1) {
        sz_size_t const partial = total / 2;
        sz_match_t const sentinel {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX,
                                   STRINGZILLA_SIZE_MAX};
        pinned_vector<sz_match_t> leading = filled_vector(total, sentinel,
                                                          pinned_allocator_<sz_match_t>(backend.runtime));
        expect_equal(backend.substrings_search(engine, haystacks, leading.data(), partial, offsets.data(),
                                               workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                               backend.runtime.stream),
                     sz_success_k);
        join_(backend.runtime, backend.runtime.stream);
        expect_equal(offsets[haystacks->count], total, "A partial capacity still names the whole total");
        for (std::size_t index = 0; index != total; ++index) {
            sz_match_t const &expected = index < partial ? matches[index] : sentinel;
            if (std::memcmp(&leading[index], &expected, sizeof(sz_match_t)) != 0)
                fail_backend_(backend.name, "a partial capacity wrote other than the leading matches");
        }
    }
    return substrings_device_matches_sorted_(matches.data(), total);
}

/** The device's matches, counts and rewrite against serial's, over one corpus and policy. */
inline void check_against_serial_(auto const &backend, device_corpus_t &corpus, pinned_strings_t const &vocabulary,
                                  std::vector<std::string> const &haystacks, sz_case_sensitivity_t sensitivity,
                                  sz_substrings_overlap_policy_t policy) {
    substrings_device_engines_t engines(vocabulary, sensitivity, policy, backend);
    substrings_device_workspace_t workspace(backend.runtime, backend.substrings_workspace, engines.device,
                                            haystacks.size());
    substrings_workspace_t host_workspace(sz_substrings_workspace, engines.host, haystacks.size());
    sz_strings_view_t const pinned_tape = corpus.pinned.view().raw, device_tape = corpus.device;
    std::vector<substrings_device_case_t> const expected = substrings_device_matches_host_(&engines.host, &pinned_tape);
    std::vector<substrings_device_case_t> const reported = device_matches_(backend, &engines.device, &device_tape,
                                                                           workspace);
    sz_size_t const device_total = reported.size();
    if (expect_equal(reported.size(), expected.size()))
        for (std::size_t index = 0; index != expected.size(); ++index) expect_equal(reported[index], expected[index]);

    // The counts come from the boundaries rather than from the match list, so they can
    // disagree with it.
    pinned_vector<sz_size_t> device_counts = filled_vector(haystacks.size(), 0,
                                                           pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<sz_size_t> serial_counts(haystacks.size(), 0);
    expect_equal(sz_substrings_counts(&engines.host, &pinned_tape, serial_counts.data(), sizeof(sz_size_t),
                                      &host_workspace.overflow, host_workspace.data(), host_workspace.bytes(), nullptr),
                 sz_success_k);
    expect_equal(backend.substrings_counts(&engines.device, &device_tape, device_counts.data(), sizeof(sz_size_t),
                                           workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                           backend.runtime.stream),
                 sz_success_k);
    join_(backend.runtime, backend.runtime.stream);
    expect_equal(workspace.overflow[0], 0);
    for (std::size_t index = 0; index != haystacks.size(); ++index)
        expect_equal(device_counts[index], serial_counts[index]);

    {
        sz_size_t counted = 0;
        for (sz_size_t const count : device_counts) counted += count;
        expect_equal(counted, device_total, "The counts and the matches come from one pass");
    }

    // Contains stops each chunk at its first match, under every policy.
    if (backend.substrings_contains) {
        std::vector<sz_u1x8_t> serial_contained(sz_size_divide_round_up(haystacks.size(), 8), 0);
        expect_equal(sz_substrings_contains(&engines.host, &pinned_tape, serial_contained.data(), host_workspace.data(),
                                            host_workspace.bytes(), nullptr),
                     sz_success_k);
        check_contains_(backend.runtime, serial_contained, [&](sz_u1x8_t *contained) {
            return backend.substrings_contains(&engines.device, &device_tape, contained, workspace.block.get(),
                                               workspace.bytes, backend.runtime.stream);
        });
    }

    if (policy == sz_substrings_overlapping_k) return;

    // The rewrite, whose device path owns a block scan and a tiled copy the serial one has
    // no analogue for.
    std::vector<std::string> replacements;
    for (std::size_t index = 0; index != vocabulary.size(); ++index)
        replacements.push_back(index % 3 == 0 ? std::string() : "<" + std::to_string(index) + ">");
    device_corpus_t replacement_corpus(backend.runtime, replacements);

    pinned_vector<sz_size_t> device_offsets = filled_vector(haystacks.size() + 1, 0,
                                                            pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<sz_size_t> serial_offsets(haystacks.size() + 1, 0);
    sz_strings_view_t const pinned_replacements = replacement_corpus.pinned.view().raw,
                            device_replacements = replacement_corpus.device;
    expect_equal(backend.substrings_replace(&engines.device, &device_tape, &device_replacements, nullptr, 0,
                                            device_offsets.data(), workspace.overflow.data(), workspace.block.get(),
                                            workspace.bytes, backend.runtime.stream),
                 sz_success_k);
    join_(backend.runtime, backend.runtime.stream);
    expect_equal(
        sz_substrings_replace(&engines.host, &pinned_tape, &pinned_replacements, nullptr, 0, serial_offsets.data(),
                              &host_workspace.overflow, host_workspace.data(), host_workspace.bytes(), nullptr),
        sz_success_k);
    for (std::size_t index = 0; index != haystacks.size() + 1; ++index)
        expect_equal(device_offsets[index], serial_offsets[index]);

    // A full target, then one holding half the rewrite, which must receive the same leading bytes.
    sz_size_t const rewritten = serial_offsets[haystacks.size()];
    std::vector<char> serial_target(rewritten);
    expect_equal(
        sz_substrings_replace(&engines.host, &pinned_tape, &pinned_replacements,
                              serial_target.empty() ? nullptr : serial_target.data(), rewritten, serial_offsets.data(),
                              &host_workspace.overflow, host_workspace.data(), host_workspace.bytes(), nullptr),
        sz_success_k);
    for (sz_size_t const capacity : {rewritten, rewritten / 2}) {
        pinned_vector<char> device_target = filled_vector(rewritten, '\x7F', pinned_allocator_<char>(backend.runtime));
        expect_equal(backend.substrings_replace(&engines.device, &device_tape, &device_replacements,
                                                capacity ? device_target.data() : nullptr, capacity,
                                                device_offsets.data(), workspace.overflow.data(), workspace.block.get(),
                                                workspace.bytes, backend.runtime.stream),
                     sz_success_k);
        join_(backend.runtime, backend.runtime.stream);
        expect_true(workspace.overflow[0] == 0 && device_offsets[haystacks.size()] == rewritten);
        for (std::size_t index = 0; index != rewritten; ++index)
            expect_equal(device_target[index], index < capacity ? serial_target[index] : '\x7F');
    }
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

/**
 *  @brief The device's BM25 against the serial tier's, by byte lengths and by caller-given ones.
 *
 *  The device sums in fixed point and the host in ascending needle order, so the two agree to
 *  rounding rather than bit for bit.
 */
inline void check_bm25_against_serial_(auto const &backend, device_corpus_t &corpus, pinned_strings_t const &vocabulary,
                                       std::vector<std::string> const &haystacks, sz_case_sensitivity_t sensitivity) {
    substrings_device_engines_t engines(vocabulary, sensitivity, sz_substrings_overlapping_k, backend);
    substrings_device_workspace_t workspace(backend.runtime, backend.substrings_workspace, engines.device,
                                            haystacks.size());
    substrings_workspace_t host_workspace(sz_substrings_workspace, engines.host, haystacks.size());
    std::size_t const needles_count = engines.host.needles_count;
    pinned_vector<sz_f32_t> weights = filled_vector(needles_count, {}, pinned_allocator_<sz_f32_t>(backend.runtime)),
                            given_lengths = filled_vector(haystacks.size(), {},
                                                          pinned_allocator_<sz_f32_t>(backend.runtime));
    for (std::size_t index = 0; index != needles_count; ++index) weights[index] = 0.5f + (float)(index % 7) * 0.25f;
    double bytes_total = 0, given_total = 0;
    for (std::size_t index = 0; index != haystacks.size(); ++index) {
        given_lengths[index] = (sz_f32_t)(1 + index % 5);
        bytes_total += haystacks[index].size(), given_total += given_lengths[index];
    }

    for (sz_f32_t const *lengths : {(sz_f32_t const *)nullptr, (sz_f32_t const *)given_lengths.data()}) {
        double const average = (lengths ? given_total : bytes_total) / haystacks.size();
        sz_substrings_bm25_t const parameters {1.2f, 0.75f, (sz_f32_t)(average > 0 ? average : 1)};
        std::vector<sz_f32_t> serial_scores(haystacks.size(), -1);
        pinned_vector<sz_f32_t> device_scores = filled_vector(haystacks.size(), -1,
                                                              pinned_allocator_<sz_f32_t>(backend.runtime));
        sz_strings_view_t const pinned_tape = corpus.pinned.view().raw, device_tape = corpus.device;
        expect_equal(sz_substrings_bm25_scores(&engines.host, &pinned_tape, lengths, &parameters, weights.data(),
                                               serial_scores.data(), sizeof(sz_f32_t), host_workspace.data(),
                                               host_workspace.bytes(), nullptr),
                     sz_success_k);
        expect_equal(backend.substrings_bm25_scores(&engines.device, &device_tape, lengths, &parameters, weights.data(),
                                                    device_scores.data(), sizeof(sz_f32_t), workspace.block.get(),
                                                    workspace.bytes, backend.runtime.stream),
                     sz_success_k);
        join_(backend.runtime, backend.runtime.stream);
        for (std::size_t index = 0; index != haystacks.size(); ++index)
            expect_near(device_scores[index], serial_scores[index], bm25_tolerance_k);
    }
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

/** One vocabulary against one corpus under every policy. */
inline void check_policies_(auto const &backend, std::vector<std::string> const &haystacks,
                            std::vector<std::string> const &needles, sz_case_sensitivity_t sensitivity) {
    device_corpus_t corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime, needles);
    check_against_serial_(backend, corpus, vocabulary, haystacks, sensitivity, sz_substrings_overlapping_k);
    check_against_serial_(backend, corpus, vocabulary, haystacks, sensitivity, sz_substrings_leftmost_longest_k);
    check_against_serial_(backend, corpus, vocabulary, haystacks, sensitivity, sz_substrings_leftmost_first_k);
    check_bm25_against_serial_(backend, corpus, vocabulary, haystacks, sensitivity);
}

#pragma endregion Substrings Helpers

#pragma region Substrings Checks

/** The chunk-boundary cases a single-chain host walk cannot express. */
inline void check_substrings_device_unit_(auto const &backend) {
    // The device walk is chunked and the host walk is not, so a match spanning a chunk boundary is
    // the one thing this can get wrong that the CPU suite cannot see.
    check_policies_(backend, {"ushers"}, {"he", "she", "his", "hers"}, sz_cased_k);
    check_policies_(backend, {"Straße", "STRASSE"}, {"strasse", "sse", "s"}, sz_uncased_k);

    // The Kelvin sign folds to one ASCII byte, contracting three source bytes into one folded one.
    check_policies_(backend, {"\xE2\x84\xAA elvin", "kelvin"}, {"k", "kelvin"}, sz_uncased_k);

    // Malformed UTF-8 in the haystack, which an uncased walk resynchronizes past byte by byte.
    check_policies_(backend,
                    {std::string("ab\xFF" "cd", 5), // "\xFFc" is one escape
                     "abcd"},
                    {"ab", "cd"}, sz_uncased_k);

    // 45 haystacks run past one ballot and end mid-byte, so the bitmap's tail bits count too.
    std::vector<std::string> batch(45, "us");
    for (std::size_t index = 1; index < batch.size(); index += 3) batch[index] = "ushers";
    check_policies_(backend, batch, {"he", "she", "his", "hers"}, sz_cased_k);
}

/** Random corpora wide enough that the planner cuts several chunks per haystack. */
inline void check_substrings_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    std::string folded_edges;
    std::string const folded_tile = std::string(63, 'x') + "ßſKﬃStraße .";
    for (unsigned repeat = 0; repeat != 128; ++repeat) folded_edges += folded_tile;
    check_policies_(backend, {"sßſKﬃStraße", std::string("s\xc0\x80SS", 5), folded_edges},
                    {"s", "ss", "k", "ffi", "strasse"}, sz_uncased_k);

    char const *const alphabets[] = {"ab", "abcdefgh", "abcdefghijklmnopqrstuvwxyz"};
    std::size_t const rounds = scaled_iterations(8);

    for (std::size_t round = 0; round != rounds; ++round) {
        char const *const alphabet = alphabets[round % 3];
        std::vector<std::string> needles, haystacks;
        for (std::size_t index = 0; index != 1 + (round * 7) % 24; ++index)
            needles.push_back(random_string(generator, 1 + (index * 3 + round) % 7, alphabet));
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
        // Long enough that the planner cuts several chunks out of one haystack, which is the
        // regime the warm-up exists for; a corpus of short haystacks never crosses a chunk
        // boundary at all.
        for (std::size_t index = 0; index != 1 + (round * 5) % 9; ++index)
            haystacks.push_back(random_string(generator, 4096 + index * 977, alphabet));
        std::string mixed = haystacks.back();
        mixed.insert(mixed.size() / 3, "Straße ÄÖÜ \xE2\x84\xAA");
        haystacks.push_back(mixed);
        std::string uppercased = haystacks.front();
        for (char &character : uppercased) character = (char)std::toupper((unsigned char)character);
        haystacks.push_back(uppercased);
        end_off_word_(haystacks);
        check_policies_(backend, haystacks, needles, sz_cased_k);
        check_policies_(backend, haystacks, needles, sz_uncased_k);
    }

    // A vocabulary wider than a block's tally, so needles hash into shared slots and
    // spill past them.
    {
        std::vector<std::string> needles, haystacks;
        for (std::size_t index = 0; index != 6000; ++index)
            needles.push_back(random_string(generator, 2 + index % 4, "abcdefghijklmnopqrstuvwxyz"));
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
        for (std::size_t index = 0; index != 64; ++index)
            haystacks.push_back(random_string(generator, 256 + index * 97, "abcdefghijklmnopqrstuvwxyz"));
        // Short documents past a residency wave, so the grid holds many blocks, each with its
        // own overflow row.
        for (std::size_t index = 0; index != 4096; ++index)
            haystacks.push_back(random_string(generator, 16 + index % 97, "abcdefghijklmnopqrstuvwxyz"));
        // A haystack spelling every needle seats more of them than a tally holds, twice in
        // one threadgroup's run.
        std::string every_needle;
        for (std::string const &needle : needles) every_needle += needle + "#";
        haystacks[0] = every_needle;
        haystacks.insert(haystacks.begin() + 64, every_needle);
        device_corpus_t corpus(backend.runtime, haystacks);
        pinned_strings_t const vocabulary = staged_(backend.runtime, needles);
        expect_true(vocabulary.size() > 4096);
        check_bm25_against_serial_(backend, corpus, vocabulary, haystacks, sz_cased_k);
    }

    // Documents long enough for a cluster of blocks to walk each of them together, among short ones
    // a block scores alone, under a tally of a slot per needle and under a hashed one.
    {
        std::vector<std::string> haystacks;
        for (std::size_t index = 0; index != 20; ++index)
            haystacks.push_back(random_string(generator, index % 7 == 3 ? (std::size_t)3 << 20 : 512 + index * 31,
                                              "abcdefghijklmnopqrstuvwxyz"));
        device_corpus_t corpus(backend.runtime, haystacks);
        for (std::size_t const needles_count : {(std::size_t)300, (std::size_t)6000}) {
            std::vector<std::string> needles;
            for (std::size_t index = 0; index != needles_count; ++index)
                needles.push_back(random_string(generator, 2 + index % 4, "abcdefghijklmnopqrstuvwxyz"));
            std::sort(needles.begin(), needles.end());
            needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
            pinned_strings_t const vocabulary = staged_(backend.runtime, needles);
            check_bm25_against_serial_(backend, corpus, vocabulary, haystacks, sz_cased_k);
        }
    }

    // Nucleotides, where the whole hot tier is five columns wide and fits a block's shared memory.
    {
        std::vector<std::string> needles, haystacks;
        for (std::size_t index = 0; index != 300; ++index)
            needles.push_back(random_string(generator, 4 + index % 13, "ACGT"));
        std::sort(needles.begin(), needles.end());
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
        for (std::size_t index = 0; index != 6; ++index) {
            std::string haystack = random_string(generator, 20000 + index * 4099, "ACGT");
            for (std::size_t offset = 61; offset < haystack.size(); offset += 997) haystack[offset] = 'N';
            haystacks.push_back(haystack);
        }
        check_policies_(backend, haystacks, needles, sz_cased_k);
    }

    // One haystack far wider than a chunk, so the boundary case is hit many times over in
    // a single walk.
    {
        std::vector<std::string> const needles {"the", "there", "here", "her", "he"};
        std::vector<std::string> haystacks {random_string(generator, 1 << 20, "the ")};
        // The rewrite spans many tiles.
        check_policies_(backend, haystacks, needles, sz_cased_k);
    }
}

/** What the device verbs refuse, and the overflow word a round past its budget writes. */
inline void check_substrings_device_safety_(auto const &backend) {
    std::vector<std::string> const needles {"ab", "cd"};
    std::vector<std::string> const haystacks {"abcdabcd"};
    device_corpus_t corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime, needles);
    substrings_device_engines_t engines(vocabulary, sz_cased_k, sz_substrings_overlapping_k, backend);
    substrings_device_workspace_t workspace(backend.runtime, backend.substrings_workspace, engines.device,
                                            haystacks.size());
    sz_strings_view_t const device_tape = corpus.device;

    // A device verb refuses host memory rather than reading it from a kernel, whatever
    // else is resident.
    {
        std::vector<sz_size_t> host_counts(haystacks.size(), 0);
        expect_equal(backend.substrings_counts(&engines.device, &device_tape, host_counts.data(), sizeof(sz_size_t),
                                               workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                               backend.runtime.stream),
                     sz_device_memory_mismatch_k);
        std::vector<sz_u64_t> host_workspace(sz_size_divide_round_up(workspace.bytes, sizeof(sz_u64_t)));
        pinned_vector<sz_size_t> counts = filled_vector(haystacks.size(), 0,
                                                        pinned_allocator_<sz_size_t>(backend.runtime));
        expect_equal(backend.substrings_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t),
                                               workspace.overflow.data(), host_workspace.data(), workspace.bytes,
                                               backend.runtime.stream),
                     sz_device_memory_mismatch_k);
    }

    // A null, misaligned or short workspace and a null overflow word are refused before any launch.
    {
        pinned_vector<sz_size_t> offsets = filled_vector(haystacks.size() + 1, 0,
                                                         pinned_allocator_<sz_size_t>(backend.runtime));
        for (auto [block, bytes] : {std::pair<char *, sz_size_t> {nullptr, workspace.bytes},
                                    std::pair<char *, sz_size_t> {workspace.block.get() + 1, workspace.bytes - 1},
                                    std::pair<char *, sz_size_t> {workspace.block.get(), workspace.bytes - 1}})
            expect_equal(backend.substrings_search(&engines.device, &device_tape, nullptr, 0, offsets.data(),
                                                   workspace.overflow.data(), block, bytes, backend.runtime.stream),
                         sz_unexpected_dimensions_k);
        expect_equal(backend.substrings_search(&engines.device, &device_tape, nullptr, 0, offsets.data(), nullptr,
                                               workspace.block.get(), workspace.bytes, backend.runtime.stream),
                     sz_unexpected_dimensions_k);
    }

    // A host bitmap is refused too, and an empty batch writes none.
    if (backend.substrings_contains) {
        std::vector<sz_u1x8_t> host_contained(1, 0);
        sz_strings_view_t const empty {};
        expect_equal(backend.substrings_contains(&engines.device, &device_tape, host_contained.data(),
                                                 workspace.block.get(), workspace.bytes, backend.runtime.stream),
                     sz_device_memory_mismatch_k);
        expect_equal(backend.substrings_contains(&engines.device, &empty, nullptr, workspace.block.get(),
                                                 workspace.bytes, backend.runtime.stream),
                     sz_success_k);
    }

    // An output stride of zero cannot address one entry per haystack, whatever the haystack count.
    {
        pinned_vector<sz_size_t> counts = filled_vector(haystacks.size(), STRINGZILLA_SIZE_MAX,
                                                        pinned_allocator_<sz_size_t>(backend.runtime));
        expect_equal(
            backend.substrings_counts(&engines.device, &device_tape, counts.data(), 0, workspace.overflow.data(),
                                      workspace.block.get(), workspace.bytes, backend.runtime.stream),
            sz_unexpected_dimensions_k);
        expect_equal(counts[0], STRINGZILLA_SIZE_MAX);
    }

    // A capacity of none is a size query: the last boundary names the total and nothing overflows.
    {
        pinned_vector<sz_size_t> offsets = filled_vector(haystacks.size() + 1, 0,
                                                         pinned_allocator_<sz_size_t>(backend.runtime));
        expect_equal(backend.substrings_search(&engines.device, &device_tape, nullptr, 0, offsets.data(),
                                               workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                               backend.runtime.stream),
                     sz_success_k);
        join_(backend.runtime, backend.runtime.stream);
        expect_true(offsets[haystacks.size()] == 4 && workspace.overflow[0] == 0);
    }

    // A substitution over matches that share bytes is not a function, so the overlapping policy is
    // refused before anything is launched.
    {
        std::vector<std::string> const replacements {"x", "y"};
        device_corpus_t replacement_corpus(backend.runtime, replacements);
        pinned_vector<sz_size_t> offsets = filled_vector(haystacks.size() + 1, 0,
                                                         pinned_allocator_<sz_size_t>(backend.runtime));
        sz_strings_view_t const device_replacements = replacement_corpus.device;
        expect_equal(backend.substrings_replace(&engines.device, &device_tape, &device_replacements, nullptr, 0,
                                                offsets.data(), workspace.overflow.data(), workspace.block.get(),
                                                workspace.bytes, backend.runtime.stream),
                     sz_status_unknown_k);
    }

    // "aaaa" holds three overlapping "aa" and a leftmost cover of two. A budget of three keeps all
    // three, and the last boundary names the two the cover kept; a budget of two is outrun by the
    // raw matches the walk finds before any cover, though the cover's two would have fit it.
    {
        device_corpus_t run(backend.runtime, std::vector<std::string> {"aaaa"});
        device_corpus_t replacement_corpus(backend.runtime, std::vector<std::string> {"b"});
        pinned_strings_t const pair = staged_(backend.runtime, std::vector<std::string> {"aa"});
        sz_strings_view_t const run_tape = run.device, device_replacements = replacement_corpus.device;
        for (sz_size_t const budget : {(sz_size_t)3, (sz_size_t)2}) {
            substrings_device_engines_t covered(pair, sz_cased_k, sz_substrings_leftmost_first_k, backend, budget);
            substrings_device_workspace_t own(backend.runtime, backend.substrings_workspace, covered.device, 1);
            sz_size_t const raw_past_budget = 3 - budget;
            pinned_vector<sz_size_t> offsets = filled_vector(2, 0, pinned_allocator_<sz_size_t>(backend.runtime));
            pinned_vector<sz_match_t> matches = filled_vector(2, {}, pinned_allocator_<sz_match_t>(backend.runtime));
            expect_equal(
                backend.substrings_search(&covered.device, &run_tape, matches.data(), matches.size(), offsets.data(),
                                          own.overflow.data(), own.block.get(), own.bytes, backend.runtime.stream),
                sz_success_k);
            join_(backend.runtime, backend.runtime.stream);
            expect_equal(own.overflow[0], raw_past_budget);
            if (!raw_past_budget) expect_true(offsets[1] == 2 && matches[1].byte_offset == 2);

            pinned_vector<sz_size_t> counts = filled_vector(1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
            own.overflow[0] = STRINGZILLA_SIZE_MAX;
            expect_equal(
                backend.substrings_counts(&covered.device, &run_tape, counts.data(), sizeof(sz_size_t),
                                          own.overflow.data(), own.block.get(), own.bytes, backend.runtime.stream),
                sz_success_k);
            join_(backend.runtime, backend.runtime.stream);
            expect_equal(own.overflow[0], raw_past_budget);
            if (!raw_past_budget) expect_equal(counts[0], 2);

            pinned_vector<char> target = filled_vector(2, '\x7F', pinned_allocator_<char>(backend.runtime));
            own.overflow[0] = STRINGZILLA_SIZE_MAX;
            expect_equal(backend.substrings_replace(&covered.device, &run_tape, &device_replacements, target.data(),
                                                    target.size(), offsets.data(), own.overflow.data(), own.block.get(),
                                                    own.bytes, backend.runtime.stream),
                         sz_success_k);
            join_(backend.runtime, backend.runtime.stream);
            expect_equal(own.overflow[0], raw_past_budget);
            if (!raw_past_budget) expect_true(offsets[1] == 2 && target[0] == 'b' && target[1] == 'b');
        }
    }

    // A workspace sized for one haystack is refused for two, and so is a round past the haystacks
    // budget, before anything is launched.
    {
        device_corpus_t pair(backend.runtime, std::vector<std::string> {"abcd", "abcd"});
        sz_strings_view_t const vocabulary_strings = vocabulary.view().raw;
        sz_substrings_engine_t narrow {};
        pinned_vector<sz_size_t> offsets = filled_vector(3, 0, pinned_allocator_<sz_size_t>(backend.runtime));
        expect_equal(
            backend.substrings_init(&narrow, &vocabulary_strings, sz_cased_k, sz_substrings_overlapping_k,
                                    STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 1, nullptr, backend.runtime.stream),
            sz_success_k);
        sz_workspace_t refused {};
        expect_equal(backend.substrings_workspace(&narrow, 2, 0, &refused, backend.runtime.stream),
                     sz_unexpected_dimensions_k);
        substrings_device_workspace_t single(backend.runtime, backend.substrings_workspace, narrow, 1);
        sz_strings_view_t const pair_tape = pair.device;
        expect_equal(backend.substrings_search(&narrow, &pair_tape, nullptr, 0, offsets.data(), single.overflow.data(),
                                               single.block.get(), single.bytes, backend.runtime.stream),
                     sz_unexpected_dimensions_k);
        expect_equal(backend.substrings_search(&engines.device, &pair_tape, nullptr, 0, offsets.data(),
                                               workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                               backend.runtime.stream),
                     sz_unexpected_dimensions_k);
        sz_substrings_engine_free(&narrow, backend.runtime.stream);
    }
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

/** A haystacks tape whose payload a device verb cannot read whole is refused before any launch: one
 *  in pageable memory on every backend, and on Metal, which reads the offsets on the host once at
 *  entry, one whose last offset runs past its payload's block. CUDA and ROCm check the payload's
 *  first byte alone, as their offsets may live where the host cannot read them. The same offsets
 *  over a whole pinned payload are found, so each refusal is its payload's. */
inline void check_substrings_device_truncated_(auto const &backend) {
    pinned_strings_t const vocabulary = staged_(backend.runtime, std::vector<std::string> {"ab", "cd"});
    substrings_device_engines_t engines(vocabulary, sz_cased_k, sz_substrings_overlapping_k, backend);
    substrings_device_workspace_t workspace(backend.runtime, backend.substrings_workspace, engines.device, 2);
    std::vector<char> const pageable {'a', 'b', 'c', 'd', 'a', 'b', 'c', 'd'};
    pinned_vector<char> const short_payload = copied_vector({pageable.begin(), pageable.end() - 1},
                                                            pinned_allocator_<char>(backend.runtime));
    sz_u32_t const two_strings[] = {0, 4, 8};
    pinned_vector<sz_u32_t> const offsets = copied_vector(two_strings, pinned_allocator_<sz_u32_t>(backend.runtime));
    std::vector<char const *> payloads {pageable.data()};
    if (backend.runtime.capabilities & sz_cap_metal_k) payloads.push_back(short_payload.data());
    pinned_vector<sz_size_t> boundaries = filled_vector(3, STRINGZILLA_SIZE_MAX,
                                                        pinned_allocator_<sz_size_t>(backend.runtime));
    for (char const *payload : payloads) {
        sz_strings_view_t const truncated = strings_view_t(payload, offsets.data(), 2).raw;
        expect_equal(backend.substrings_search(&engines.device, &truncated, nullptr, 0, boundaries.data(),
                                               workspace.overflow.data(), workspace.block.get(), workspace.bytes,
                                               backend.runtime.stream),
                     sz_device_memory_mismatch_k);
    }
    join_(backend.runtime, backend.runtime.stream);
    expect_true(workspace.overflow[0] == STRINGZILLA_SIZE_MAX &&
                std::all_of(boundaries.begin(), boundaries.end(),
                            [](sz_size_t boundary) { return boundary == STRINGZILLA_SIZE_MAX; }));
    pinned_vector<char> const whole = copied_vector({pageable.begin(), pageable.end()},
                                                    pinned_allocator_<char>(backend.runtime));
    sz_strings_view_t const reachable = strings_view_t(whole.data(), offsets.data(), 2).raw;
    expect_equal(
        backend.substrings_search(&engines.device, &reachable, nullptr, 0, boundaries.data(), workspace.overflow.data(),
                                  workspace.block.get(), workspace.bytes, backend.runtime.stream),
        sz_success_k);
    join_(backend.runtime, backend.runtime.stream);
    expect_true(boundaries[0] == 0 && boundaries[1] == 2 && boundaries[2] == 4 && workspace.overflow[0] == 0);
}

/** Rounds of one engine on two streams at once, each in its own workspace and overflow word, which
 *  must agree with a lone stream's answers. */
inline void check_substrings_device_streams_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    stream_t const second(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    std::vector<std::string> haystacks;
    for (std::size_t index = 0; index != 64; ++index)
        haystacks.push_back(std::string(4096 + index * 131, 'a') + "ushers she sells" + std::string(index, 'e'));
    device_corpus_t corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime, std::vector<std::string> {"he", "she", "aa", "hers"});
    substrings_device_engines_t engines(vocabulary, sz_cased_k, sz_substrings_leftmost_longest_k, backend);
    substrings_device_workspace_t first(backend.runtime, backend.substrings_workspace, engines.device,
                                        haystacks.size()),
        other(backend.runtime, backend.substrings_workspace, engines.device, haystacks.size());
    sz_strings_view_t const tape = corpus.device;
    pinned_vector<sz_size_t> offsets = filled_vector(haystacks.size() + 1, 0,
                                                     pinned_allocator_<sz_size_t>(backend.runtime)),
                             other_offsets = filled_vector(haystacks.size() + 1, 0,
                                                           pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.substrings_search(&engines.device, &tape, nullptr, 0, offsets.data(), first.overflow.data(),
                                           first.block.get(), first.bytes, queue),
                 sz_success_k);
    join_(backend.runtime, queue);
    sz_size_t const total = offsets[haystacks.size()];
    pinned_vector<sz_match_t> matches = filled_vector(total, {}, pinned_allocator_<sz_match_t>(backend.runtime)),
                              other_matches = filled_vector(total, {}, pinned_allocator_<sz_match_t>(backend.runtime));
    for (int round = 0; round != 4; ++round) {
        expect_equal(backend.substrings_search(&engines.device, &tape, matches.data(), total, offsets.data(),
                                               first.overflow.data(), first.block.get(), first.bytes, queue),
                     sz_success_k);
        expect_equal(
            backend.substrings_search(&engines.device, &tape, other_matches.data(), total, other_offsets.data(),
                                      other.overflow.data(), other.block.get(), other.bytes, second.handle),
            sz_success_k);
    }
    join_(backend.runtime, queue), join_(backend.runtime, second.handle);
    expect_true(first.overflow[0] == 0 && other.overflow[0] == 0);
    expect_true(std::equal(offsets.begin(), offsets.end(), other_offsets.begin()));
    if (std::memcmp(matches.data(), other_matches.data(), total * sizeof(sz_match_t)) != 0)
        fail_backend_(backend.name, "two streams in separate workspaces disagreed");

    // A copy queued behind a round lands its offsets in another block and in plain host memory.
    pinned_vector<sz_size_t> landed = filled_vector(offsets.size(), 7, pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<sz_size_t> pageable(offsets.size(), 7);
    sz_size_t const offsets_bytes = offsets.size() * sizeof(sz_size_t);
    expect_equal(backend.substrings_search(&engines.device, &tape, matches.data(), total, offsets.data(),
                                           first.overflow.data(), first.block.get(), first.bytes, queue),
                 sz_success_k);
    expect_equal(sz_memory_copy_best(landed.data(), offsets.data(), offsets_bytes, backend.runtime.capabilities, queue),
                 sz_success_k);
    expect_equal(
        sz_memory_copy_best(pageable.data(), offsets.data(), offsets_bytes, backend.runtime.capabilities, queue),
        sz_success_k);
    join_(backend.runtime, queue);
    expect_true(std::equal(landed.begin(), landed.end(), other_offsets.begin()));
    expect_true(std::equal(pageable.begin(), pageable.end(), other_offsets.begin()));
}

#if STRINGZILLA_ARCH_CUDA_

/** Warmed counts, search and replace rounds from two threads on two streams, each in its own
 *  workspace, that allocate, wait and read back nothing. */
inline void check_substrings_device_warmed_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    stream_t const second(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    std::vector<std::string> haystacks;
    for (std::size_t index = 0; index != 32; ++index)
        haystacks.push_back(std::string(2048 + index * 61, 'x') + "ushers" + std::string(index, 'h'));
    device_corpus_t corpus(backend.runtime, haystacks),
        replacement_corpus(backend.runtime, std::vector<std::string> {"1", "22", "333"});
    pinned_strings_t const vocabulary = staged_(backend.runtime, std::vector<std::string> {"he", "she", "hers"});
    substrings_device_engines_t engines(vocabulary, sz_cased_k, sz_substrings_leftmost_longest_k, backend);
    substrings_device_workspace_t first(backend.runtime, backend.substrings_workspace, engines.device,
                                        haystacks.size()),
        other(backend.runtime, backend.substrings_workspace, engines.device, haystacks.size());
    sz_strings_view_t const tape = corpus.device, replacements = replacement_corpus.device;
    std::size_t const capacity = 1 << 16;
    auto const outputs = [&] {
        struct match_outputs_t {
            pinned_vector<sz_size_t> counts, offsets;
            pinned_vector<sz_match_t> matches;
            pinned_vector<char> target;
        };
        return match_outputs_t {filled_vector(haystacks.size(), {}, pinned_allocator_<sz_size_t>(backend.runtime)),
                                filled_vector(haystacks.size() + 1, {}, pinned_allocator_<sz_size_t>(backend.runtime)),
                                filled_vector(capacity, {}, pinned_allocator_<sz_match_t>(backend.runtime)),
                                filled_vector(capacity, {}, pinned_allocator_<char>(backend.runtime))};
    };
    auto mine = outputs(), theirs = outputs();
    auto const rounds = [&](std::size_t count, sz_stream_t stream, substrings_device_workspace_t &own, auto &out) {
        for (std::size_t round = 0; round != count; ++round) {
            expect_equal(backend.substrings_counts(&engines.device, &tape, out.counts.data(), sizeof(sz_size_t),
                                                   own.overflow.data(), own.block.get(), own.bytes, stream),
                         sz_success_k);
            expect_equal(
                backend.substrings_search(&engines.device, &tape, out.matches.data(), capacity, out.offsets.data(),
                                          own.overflow.data(), own.block.get(), own.bytes, stream),
                sz_success_k);
            expect_equal(
                backend.substrings_replace(&engines.device, &tape, &replacements, out.target.data(), capacity,
                                           out.offsets.data(), own.overflow.data(), own.block.get(), own.bytes, stream),
                sz_success_k);
        }
    };
    rounds(1, queue, first, mine);
    join_(backend.runtime, queue);
    rounds(1, second.handle, other, theirs);
    join_(backend.runtime, queue), join_(backend.runtime, second.handle);
    std::size_t allocations = 0, waits = 0, readbacks = 0;
    {
        execution_tracer_t tracer;
        if (tracer.status != CUPTI_SUCCESS) fail_backend_(backend.name, "CUPTI cannot trace the warmed rounds");
        std::thread thread([&] { rounds(3, second.handle, other, theirs); });
        rounds(3, queue, first, mine);
        thread.join();
        allocations = tracer.allocations, waits = tracer.waits, readbacks = tracer.readbacks;
    }
    join_(backend.runtime, queue), join_(backend.runtime, second.handle);
    if (allocations + waits + readbacks)
        fail_backend_(backend.name, fmt::format("warmed rounds took {} allocations, {} waits, {} readbacks",
                                                allocations, waits, readbacks)
                                        .c_str());
    expect_true(first.overflow[0] == 0 && other.overflow[0] == 0);
    expect_true(std::equal(mine.counts.begin(), mine.counts.end(), theirs.counts.begin()));
    expect_true(std::equal(mine.offsets.begin(), mine.offsets.end(), theirs.offsets.begin()));
    std::size_t const written = min_of<std::size_t>(mine.offsets[haystacks.size()], capacity);
    expect_true(std::equal(mine.target.begin(), mine.target.begin() + written, theirs.target.begin()));
}

#endif // STRINGZILLA_ARCH_CUDA_

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

/** One counts call captured on a caller-owned queue, which holds kernels and memsets alone and
 *  replays to the counts a plain call writes. */
inline void check_substrings_device_replay_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    std::vector<std::string> haystacks;
    for (std::size_t index = 0; index != 32; ++index)
        haystacks.push_back(std::string(2048 + index * 61, 'x') + "ushers" + std::string(index, 'h'));
    device_corpus_t corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime, std::vector<std::string> {"he", "she", "hers"});
    substrings_device_engines_t engines(vocabulary, sz_cased_k, sz_substrings_leftmost_longest_k, backend);
    substrings_device_workspace_t workspace(backend.runtime, backend.substrings_workspace, engines.device,
                                            haystacks.size());
    sz_strings_view_t const tape = corpus.device;
    pinned_vector<sz_size_t> counts = filled_vector(haystacks.size(), 0, pinned_allocator_<sz_size_t>(backend.runtime)),
                             replayed = filled_vector(haystacks.size(), 7,
                                                      pinned_allocator_<sz_size_t>(backend.runtime));
    auto const count_on = [&](sz_size_t *output, sz_stream_t stream) {
        return backend.substrings_counts(&engines.device, &tape, output, sizeof(sz_size_t), workspace.overflow.data(),
                                         workspace.block.get(), workspace.bytes, stream);
    };
    expect_equal(count_on(counts.data(), queue), sz_success_k);
    join_(backend.runtime, queue);
    expect_equal(workspace.overflow[0], 0);
    workspace.overflow[0] = STRINGZILLA_SIZE_MAX;
    check_graph_replay_(backend.runtime, [&](sz_stream_t adopted) { return count_on(replayed.data(), adopted); });
    expect_equal(workspace.overflow[0], 0);
    expect_true(std::equal(replayed.begin(), replayed.end(), counts.begin()));
}

#endif

#pragma endregion Substrings Checks

#pragma region Regex Checks

/** One vocabulary of patterns compiled twice under one case sensitivity:
 *  for the host and for @c stream 's device. */
struct regex_device_engines_t {

    /** What the serial oracle's engine is built from. */
    handle_checked_heap_t heap;

    /** The serial oracle's engine, in plain host memory. */
    sz_regex_engine_t host {};

    /** The device's engine, in pinned memory, as the host builds it in place. */
    sz_regex_engine_t device {};
    sz_stream_t stream;

    regex_device_engines_t(pinned_strings_t const &vocabulary, auto const &backend, sz_case_sensitivity_t sensitivity,
                           sz_size_t matches_budget = 0)
        : stream(backend.runtime.stream) {
        sz_strings_view_t const patterns = vocabulary.view().raw;
        expect_equal(regex_serial_.init(&host, &patterns, sensitivity, 0, nullptr, &heap.allocator, nullptr),
                     sz_success_k);
        expect_equal(backend.regex_init(&device, &patterns, sensitivity, matches_budget, nullptr, nullptr,
                                        backend.runtime.stream),
                     sz_success_k);
    }
    regex_device_engines_t(regex_device_engines_t const &) = delete;
    regex_device_engines_t &operator=(regex_device_engines_t const &) = delete;
    ~regex_device_engines_t() noexcept { reset(); }
    void reset() noexcept {
        sz_regex_engine_free(&device, stream);
        sz_regex_engine_free(&host, nullptr);
    }
};

/** A device workspace of the @p size, fastest by default, @p backend reports for @p engine over the
 *  haystacks of @p corpus, and a pinned overflow word, which device calls write in stream order. */
struct regex_device_workspace_t {
    sz_size_t bytes = 0;
    std::unique_ptr<char, device_block_release_t> block;
    pinned_vector<sz_size_t> overflow;

    regex_device_workspace_t(auto const &backend, sz_regex_engine_t const &engine, device_corpus_t const &corpus,
                             sz_size_t sz_workspace_shape_t::*size = &sz_workspace_shape_t::fastest_bytes)
        : overflow(filled_vector(1, STRINGZILLA_SIZE_MAX, pinned_allocator_<sz_size_t>(backend.runtime))) {
        device_policy_allocator<char> const allocator(backend.runtime.device, backend.runtime.stream);
        sz_size_t haystacks_bytes = 0;
        sz_workspace_t needed {};
        for (sz_string_view_t const &view : views_of_(corpus.pinned)) haystacks_bytes += view.length;
        expect_equal(backend.regex_workspace(&engine, corpus.pinned.view().raw.count, haystacks_bytes, &needed,
                                             backend.runtime.stream),
                     sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        bytes = needed.device.*size;
        block = {allocator.allocate(bytes), {allocator, bytes}};
    }
    sz_size_t *word() noexcept { return overflow.data(); }
};

/** Whether two located matches, or two rows of groups, are one. */
inline bool regex_same_match_(sz_match_t const &device, sz_match_t const &serial) {
    return device.haystack_index == serial.haystack_index && device.needle_index == serial.needle_index &&
           device.byte_offset == serial.byte_offset && device.byte_length == serial.byte_length;
}

/** The device's boundaries, matches and counts against serial's over @p corpus, in order, under
 *  capacities holding them all and fewer, which leave the rest unwritten. */
inline void check_regex_searches_against_serial_(auto const &backend, device_corpus_t const &corpus,
                                                 regex_device_engines_t &engines) {
    sz_strings_view_t const pinned_tape = corpus.pinned.view().raw, device_tape = corpus.device;
    sz_stream_t const stream = backend.runtime.stream;
    std::size_t const count = pinned_tape.count;

    regex_device_workspace_t workspace(backend, engines.device, corpus);
    regex_workspace_t host_workspace(regex_serial_.workspace, &engines.host, views_of_(corpus.pinned));
    std::vector<sz_size_t> serial_offsets(count + 1, 0);
    expect_equal(regex_serial_.search(&engines.host, &pinned_tape, nullptr, 0, serial_offsets.data(),
                                      &host_workspace.overflow, host_workspace.data(), host_workspace.bytes(), nullptr),
                 sz_success_k);
    std::size_t const total = serial_offsets[count];
    std::vector<sz_match_t> serial_matches(total);
    expect_equal(regex_serial_.search(&engines.host, &pinned_tape, serial_matches.data(), total, serial_offsets.data(),
                                      &host_workspace.overflow, host_workspace.data(), host_workspace.bytes(), nullptr),
                 sz_success_k);

    sz_match_t const untouched {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX};
    for (std::size_t const capacity : {total, total / 2}) {
        pinned_vector<sz_size_t> offsets = filled_vector(count + 1, STRINGZILLA_SIZE_MAX,
                                                         pinned_allocator_<sz_size_t>(backend.runtime));
        pinned_vector<sz_match_t> matches = filled_vector(total + 1, untouched,
                                                          pinned_allocator_<sz_match_t>(backend.runtime));
        expect_equal(backend.regex_search(&engines.device, &device_tape, matches.data(), capacity, offsets.data(),
                                          workspace.word(), workspace.block.get(), workspace.bytes, stream),
                     sz_success_k);
        join_(backend.runtime, stream);
        expect_equal(workspace.overflow[0], 0);
        for (std::size_t index = 0; index <= count; ++index) expect_equal(offsets[index], serial_offsets[index]);
        for (std::size_t index = 0; index != capacity; ++index)
            expect_true(regex_same_match_(matches[index], serial_matches[index]));
        for (std::size_t index = capacity; index <= total; ++index)
            expect_equal(matches[index].haystack_index, STRINGZILLA_SIZE_MAX);
    }

    pinned_vector<sz_size_t> device_counts = filled_vector(count, 0, pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.regex_counts(&engines.device, &device_tape, device_counts.data(), sizeof(sz_size_t),
                                      workspace.word(), workspace.block.get(), workspace.bytes, stream),
                 sz_success_k);
    join_(backend.runtime, stream);
    expect_equal(workspace.overflow[0], 0);
    for (std::size_t index = 0; index != count; ++index)
        expect_equal(device_counts[index], serial_offsets[index + 1] - serial_offsets[index]);
}

/** Where one haystack's single match of the first pattern lies, and its first group, if any. */
struct regex_span_t {
    sz_size_t match_offset = STRINGZILLA_SIZE_MAX, match_length = 0, group_offset = 0, group_length = 0;
};

/** The device's rewrite of every match into its first group, and its rows of the first pattern's
 *  groups, against the @p spans each fixture was built to hold. */
inline void check_regex_spans_(auto const &backend, device_corpus_t const &corpus, regex_device_engines_t &engines,
                               std::vector<regex_span_t> const &spans) {
    sz_strings_view_t const device_tape = corpus.device;
    sz_stream_t const stream = backend.runtime.stream;
    std::vector<sz_string_view_t> const haystacks = views_of_(corpus.pinned);
    std::size_t const count = haystacks.size();
    expect_equal(spans.size(), count);

    // `<$1>` replaces each match: its bytes leave, its group's and two brackets arrive
    std::vector<sz_size_t> expected_rewritten(count + 1, 0), expected_rows_offsets(count + 1, 0);
    std::string expected_target;
    std::vector<sz_match_t> expected_rows;
    for (std::size_t index = 0; index != count; ++index) {
        std::string_view const text {haystacks[index].start, haystacks[index].length};
        regex_span_t const span = spans[index];
        if (span.match_offset == STRINGZILLA_SIZE_MAX) expected_target += text;
        else {
            expected_target += text.substr(0, span.match_offset);
            expected_target += '<';
            expected_target += text.substr(span.group_offset, span.group_length);
            expected_target += '>';
            expected_target += text.substr(span.match_offset + span.match_length);
            expected_rows.push_back({index, 0, span.match_offset, span.match_length});
            expected_rows.push_back({index, 1, span.group_offset, span.group_length});
        }
        expected_rewritten[index + 1] = expected_target.size();
        expected_rows_offsets[index + 1] = expected_rows.size();
    }

    device_corpus_t replacements(backend.runtime, {"<$1>"});
    sz_strings_view_t const device_replacements = replacements.device;
    std::size_t const bytes = expected_target.size();
    regex_device_workspace_t workspace(backend, engines.device, corpus);
    pinned_vector<sz_size_t> offsets = filled_vector(count + 1, STRINGZILLA_SIZE_MAX,
                                                     pinned_allocator_<sz_size_t>(backend.runtime));
    pinned_vector<char> target = filled_vector(bytes, '\x01', pinned_allocator_<char>(backend.runtime));
    expect_equal(
        backend.regex_replace(&engines.device, &device_tape, &device_replacements, target.data(), bytes, offsets.data(),
                              workspace.word(), workspace.block.get(), workspace.bytes, stream),
        sz_success_k);
    join_(backend.runtime, stream);
    expect_equal(workspace.overflow[0], 0);
    for (std::size_t index = 0; index <= count; ++index) expect_equal(offsets[index], expected_rewritten[index]);
    expect_true(std::equal(target.begin(), target.end(), expected_target.begin()));

    std::size_t const rows_capacity = 4 * count;
    pinned_vector<sz_match_t> rows = filled_vector(rows_capacity, sz_match_t {},
                                                   pinned_allocator_<sz_match_t>(backend.runtime));
    expect_equal(backend.regex_extract(&engines.device, &device_tape, 0, rows.data(), rows_capacity, offsets.data(),
                                       workspace.word(), workspace.block.get(), workspace.bytes, stream),
                 sz_success_k);
    join_(backend.runtime, stream);
    expect_equal(workspace.overflow[0], 0);
    for (std::size_t index = 0; index <= count; ++index) expect_equal(offsets[index], expected_rows_offsets[index]);
    for (std::size_t index = 0; index != expected_rows.size(); ++index)
        expect_true(regex_same_match_(rows[index], expected_rows[index]));
}

/** A haystack past every backend's window holding one match from byte 100 to near its end, with
 *  digits spread through it every 64 KiB for lookbehinds to read. */
inline std::string regex_spanning_haystack_() {
    std::string spanning(((std::size_t)1 << 26) + 4096, 'a');
    for (std::size_t offset = 1 << 16; offset < spanning.size(); offset += 1 << 16)
        spanning[offset] = static_cast<char>('0' + offset % 7);
    spanning[100] = 'q', spanning[spanning.size() - 10] = '7';
    return spanning;
}

/** The device's boundaries, matches, counts, rewrites and rows of groups against serial's, in
 *  order, under capacities holding them all and fewer, which leave the rest unwritten. */
inline void check_regex_against_serial_(auto const &backend, std::vector<std::string> const &haystacks,
                                        std::vector<std::string> const &patterns,
                                        sz_case_sensitivity_t sensitivity = sz_cased_k) {
    device_corpus_t corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime, patterns);
    regex_device_engines_t engines(vocabulary, backend, sensitivity);
    sz_strings_view_t const pinned_tape = corpus.pinned.view().raw, device_tape = corpus.device;
    sz_stream_t const stream = backend.runtime.stream;
    std::size_t const count = haystacks.size();
    sz_match_t const untouched {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX};
    regex_device_workspace_t workspace(backend, engines.device, corpus);
    regex_workspace_t host_workspace(regex_serial_.workspace, &engines.host, views_of_(corpus.pinned));
    check_regex_searches_against_serial_(backend, corpus, engines);
    if (backend.regex_contains) {
        std::vector<sz_u1x8_t> serial_contained(sz_size_divide_round_up(count, 8), 0);
        expect_equal(
            regex_serial_.contains(&engines.host, &pinned_tape, serial_contained.data(), &host_workspace.overflow,
                                   host_workspace.data(), host_workspace.bytes(), nullptr),
            sz_success_k);
        check_contains_(backend.runtime, serial_contained, [&](sz_u1x8_t *contained) {
            return backend.regex_contains(&engines.device, &device_tape, contained, workspace.word(),
                                          workspace.block.get(), workspace.bytes, stream);
        });
    }

    // Every match rewritten, the groups a replacement names read from its own span: sized first
    // with no target, as a caller sizes one, then under targets holding all of it and a third.
    std::vector<std::string> templates;
    for (std::size_t index = 0; index != patterns.size(); ++index)
        templates.push_back(index % 3 == 0 ? "<$0|$1>" : index % 3 == 1 ? "${2}~$$" : "${rest}$1x");
    device_corpus_t replacements(backend.runtime, templates);
    sz_strings_view_t const pinned_replacements = replacements.pinned.view().raw,
                            device_replacements = replacements.device;
    std::vector<sz_size_t> serial_rewritten(count + 1, 0);
    expect_equal(regex_serial_rewriting_.replace(&engines.host, &pinned_tape, &pinned_replacements, nullptr, 0,
                                                 serial_rewritten.data(), &host_workspace.overflow,
                                                 host_workspace.data(), host_workspace.bytes(), nullptr),
                 sz_success_k);
    std::size_t const bytes = serial_rewritten[count];
    std::string serial_target(bytes, '\0');
    expect_equal(
        regex_serial_rewriting_.replace(&engines.host, &pinned_tape, &pinned_replacements, serial_target.data(), bytes,
                                        serial_rewritten.data(), &host_workspace.overflow, host_workspace.data(),
                                        host_workspace.bytes(), nullptr),
        sz_success_k);
    for (std::size_t const capacity : {std::size_t(0), bytes, bytes / 3}) {
        pinned_vector<sz_size_t> offsets = filled_vector(count + 1, STRINGZILLA_SIZE_MAX,
                                                         pinned_allocator_<sz_size_t>(backend.runtime));
        pinned_vector<char> target = filled_vector(bytes + 1, '\x01', pinned_allocator_<char>(backend.runtime));
        expect_equal(backend.regex_replace(&engines.device, &device_tape, &device_replacements,
                                           capacity ? target.data() : nullptr, capacity, offsets.data(),
                                           workspace.word(), workspace.block.get(), workspace.bytes, stream),
                     sz_success_k);
        join_(backend.runtime, stream);
        expect_equal(workspace.overflow[0], 0);
        for (std::size_t index = 0; index <= count; ++index) expect_equal(offsets[index], serial_rewritten[index]);
        expect_true(std::equal(target.begin(), target.begin() + capacity, serial_target.begin()));
        expect_true(std::all_of(target.begin() + capacity, target.end(), [](char byte) { return byte == '\x01'; }));
    }

    // Every pattern's groups in each haystack's first match of it,
    // under capacities holding all rows and half.
    for (std::size_t pattern = 0; pattern != patterns.size(); ++pattern) {
        std::vector<sz_size_t> serial_rows_offsets(count + 1, 0);
        expect_equal(regex_serial_rewriting_.extract(&engines.host, &pinned_tape, pattern, nullptr, 0,
                                                     serial_rows_offsets.data(), &host_workspace.overflow,
                                                     host_workspace.data(), host_workspace.bytes(), nullptr),
                     sz_success_k);
        std::size_t const rows_count = serial_rows_offsets[count];
        std::vector<sz_match_t> serial_rows(rows_count);
        expect_equal(regex_serial_rewriting_.extract(&engines.host, &pinned_tape, pattern, serial_rows.data(),
                                                     rows_count, serial_rows_offsets.data(), &host_workspace.overflow,
                                                     host_workspace.data(), host_workspace.bytes(), nullptr),
                     sz_success_k);
        for (std::size_t const capacity : {rows_count, rows_count / 2}) {
            pinned_vector<sz_size_t> offsets = filled_vector(count + 1, STRINGZILLA_SIZE_MAX,
                                                             pinned_allocator_<sz_size_t>(backend.runtime));
            pinned_vector<sz_match_t> rows = filled_vector(rows_count + 1, untouched,
                                                           pinned_allocator_<sz_match_t>(backend.runtime));
            expect_equal(
                backend.regex_extract(&engines.device, &device_tape, pattern, rows.data(), capacity, offsets.data(),
                                      workspace.word(), workspace.block.get(), workspace.bytes, stream),
                sz_success_k);
            join_(backend.runtime, stream);
            expect_equal(workspace.overflow[0], 0);
            for (std::size_t index = 0; index <= count; ++index)
                expect_equal(offsets[index], serial_rows_offsets[index]);
            for (std::size_t index = 0; index != capacity; ++index)
                expect_true(regex_same_match_(rows[index], serial_rows[index]));
            for (std::size_t index = capacity; index <= rows_count; ++index)
                expect_equal(rows[index].haystack_index, STRINGZILLA_SIZE_MAX);
        }
    }
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

/** Priority across patterns, empty matches, anchors and word boundaries, walks wider than a chunk,
 *  folded walks, the fallbacks of vocabularies past both state budgets, and lookarounds. */
inline void check_regex_device_unit_(auto const &backend) {
    check_regex_against_serial_(backend, {"", "ab", "Hello World 42 \"quoted\" x", "line\nnext\n\n"},
                                {"\\b[A-Z][a-z]+\\b", "[0-9]+", "\"[^\"]*\""});
    check_regex_against_serial_(backend, {"Hello World", "x Zeta9 99", ""},
                                {"(?<first>[A-Z])(?<rest>[a-z]+)", "([0-9])([0-9])?", "(?<rest>\\w)\\w"});

    // A folded walk snaps a start or an end inside one codepoint's folds outward, so `ß` meets "ss"
    // and the KELVIN SIGN meets "k", and rewrites and groups copy the source bytes.
    std::vector<std::string> const folded {"Stra\xC3\x9F" "e STRASSE strasse",   // "\x9Fe" is one escape
                                           "\xE2\x84\xAA" "elvin kelvin KELVIN", // "\xAAe" is one escape
                                           "\xC3\x9F\xC3\x9F ss SS", "", "\xD0\x96\xD0\xB6 \xC3\x89\xC3\xA9 \x80"};
    check_regex_against_serial_(backend, folded, {"stra(ss|\xC3\x9F)e", "\\bk([a-z]+)", "(s)+"}, sz_uncased_k);

    // Unicode properties, Unicode whitespace and scoped case folding, as pre-tokenizers spell them.
    check_regex_against_serial_(
        backend,
        {"IT'S it'\xC5\xBF Hello W\xC3\xB6rld", "a\xC2\xA0 b\xE3\x80\x80\xE6\x9D\xB1 42 \xD9\xA3",
         "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82, \xEC\x96\xB4!\n\n", ""},
        {"(?i:'s|'t|'re)", "\\p{Lu}\\p{Ll}+", "[^\\s\\p{N}]+", "\\s+(?!\\S)|\\s+"});

    // Vocabularies past both state budgets walk position sets for starts and a PikeVM for ends.
    std::string const gaps = "ab cab a\nb ca " + std::string(300, 'c') + " a" + std::string(40, ' ') + "a";
    for (sz_case_sensitivity_t const sensitivity : {sz_cased_k, sz_uncased_k})
        check_regex_against_serial_(backend,
                                    {"ab0cdefghijklmnopq7", "a b c a\nab  ca",
                                     "Stra\xC3\x9F" "e x9", // "\x9Fe" is one escape
                                     gaps},
                                    {"[a-z].{16}[0-9]", "(?:[a-c ]{1,14}.{0,13}\\s)*(a)"}, sensitivity);

    // Empty matches between bytes, never inside a codepoint, nor where the previous match ended.
    check_regex_against_serial_(backend,
                                {"", "a", "baaab", "\xD0\xB6" "a\xD0\xB6", "\xFF\x80"}, // "\xB6a" is one escape
                                {"a*", "b|"});
    // "\\B" holds inside a letter and before stray continuation bytes too, where no verb reports it.
    // The last text is wide enough for a group of lanes to walk together.
    std::string const accented = repeat("a\xC3\xA9", 500) + "z";
    std::vector<std::string> const letters {"a\xC3\xA9z", "a\xE2\x82\xACz", "\xC3\xA9",  "ab",   "a",      "",
                                            "\xA9z",      "z\xA9",          "\x80\x80z", "\x80", "a\n\nz", "a\n",
                                            accented};
    for (std::string const pattern : {"\\B", "(?:x|\\B)", "^$", "(?m)^$"})
        check_regex_against_serial_(backend, letters, {pattern});
    check_regex_against_serial_(backend, {"one\ntwo\n", "x", "  word  "}, {"(?m)^\\w+$", "\\b", "\\z"});

    // 45 haystacks run past one ballot and end mid-byte, so the bitmap's tail bits count too.
    std::vector<std::string> batch(45, "none");
    for (std::size_t index = 2; index < batch.size(); index += 3) batch[index] = "x" + std::to_string(index);
    check_regex_against_serial_(backend, batch, {"x([0-9]+)"});

    // A rewrite shrinking long matches over many scan tiles drifts below zero, which the scans
    // of the rewritten boundaries carry as exactly as they carry counts.
    std::string shrinking;
    for (std::size_t index = 0; index != 2000; ++index) shrinking += "government minister president police ";
    check_regex_against_serial_(backend, {shrinking, "", shrinking.substr(0, 999)}, {"x", "[a-z]{6,}"});

    // A quoted span much wider than a chunk leaves end walks reaching chunk edges, and a long line
    // keeps the start-finding walk from collapsing within one.
    std::string const quoted = "\"" + std::string(9000, 'x') + "\" tail \"" + std::string(70, 'y') + "\"";
    std::string const line = std::string(5000, 'a') + " error " + std::string(5000, 'b') + "\n" + std::string(300, 'c');
    check_regex_against_serial_(backend, {quoted, line}, {"\"[^\"]*\"", ".*error.*", "[a-c]{3}"});

    // Lookarounds read the table their passes fill: nested, negated under line anchors, over folds,
    // and with contexts open across many chunks, a lookbehind's after its quote and a lookahead's
    // before its own.
    check_regex_against_serial_(backend,
                                {"cost $42 and $7.50 or 3", "key: value\nother:x", "abc xbc bc  c", "price:$5", ""},
                                {"(?<=\\$)\\d+", "\\w+(?=:)", "(?<!x)bc", "\\s+(?!\\S)"});
    check_regex_against_serial_(backend, {"abc bbc bc xc", "ab bc", "bbbc"}, {"(?<=(?<!a)b)c", "(?=b(?!c))b"});
    check_regex_against_serial_(backend, {"one foo\ntwo\nthree food\n", "foo", ""}, {"(?m)^(?!.*foo).*$"});
    check_regex_against_serial_(backend,
                                {"Stra\xC3\x9F" "e STRASSE strasse", // "\x9Fe" is one escape
                                 "\xE2\x84\xAA" "elvin kelvin",      // "\xAAe" is one escape
                                 "\xC3\x9Fs SSs ss"},
                                {"(?<=stra)(ss|\xC3\x9F)e", "k(?=elvin)", "(?<=\xC3\x9F)s"}, sz_uncased_k);
    std::string const spans = "\"" + std::string(4000, 'x') + "q" + std::string(5000, 'y') + "\" q \"" +
                              std::string(70, 'q') + "\" " + std::string(3000, 'q');
    for (sz_case_sensitivity_t const sensitivity : {sz_cased_k, sz_uncased_k})
        check_regex_against_serial_(backend, {spans, line, quoted},
                                    {"(?<=\"[^\"]*)q+", "x(?=[^\"]*\")", "(?<=error.*)b{3}", "(?<!\"[^\"]*)y"},
                                    sensitivity);

    // Literal prefixes mark candidates without the start-finding walk: keywords every 61 bytes take
    // every offset into a chunk and cross tiles, and one its haystack's end cuts short is no match.
    std::string keywords(9000, '.');
    for (std::size_t offset = 1; offset + 6 < keywords.size(); offset += 61)
        keywords.replace(offset, 6, offset % 3 ? "quokka" : "zebras");
    check_regex_against_serial_(backend, {"quo", "kka", "quokk", "aquokkaa", keywords, "zebrazebras quokkquokka", ""},
                                {"quokka", "zebras?"});

    // One-byte lookarounds read the bytes beside each slot and the multi-byte bodies walk DFAs, at
    // haystack edges and at every offset into a chunk, five of them as columns of both DFAs.
    std::string seams;
    for (std::size_t index = 0; index != 400; ++index) seams += index % 7 ? "Ab " : "$12% CD Ef Gh abc";
    check_regex_against_serial_(
        backend, {"$5", "7%", "AB", "Ab Cd", "Ab Cd ", "Ab C", seams, "abc", "c", ""},
        {"(?<=\\$)[0-9]+", "[0-9]+(?=%)", "[A-Z][a-z]+(?= [A-Z][a-z]+)", "(?<![A-Za-z])[A-Z]{2,}(?![a-z])"});
    check_regex_against_serial_(backend, {"abc", "c", "bc", "ab", seams}, {"(?<=ab)c", "(?<!ab)c", "b(?=c\\s)"});

    // Literal prefixes mark the starts even where the start-finding DFA passes its budget, as this
    // gap has it, with "error" in the first chunk of 64 slots and "disk" in the second.
    check_regex_against_serial_(backend, {std::string(60, 'x') + " error on disk"},
                                {"(?:error|warning).{0,40}(?:disk|memory|timeout)"});

    // More PikeVM end walks outlive their chunk than the records hold, so the rest wait for another
    // pass. Seven lookarounds pass both budgets, and every letter starts a walk to the line's end.
    check_regex_against_serial_(backend, {std::string(2000, 'a') + "z"},
                                {"(?!0)(?!1)(?!2)(?!3)(?!4)(?!5)(?!6)[a-z]*z"});

    // A vocabulary without lookarounds has no table of where assertions hold, so "$" never holds
    // before "c". The last pattern matches nothing here and leaves the end walks to the PikeVM.
    check_regex_against_serial_(backend, {repeat("abc", 20)}, {"ab$c", "ab", "[qr]*q[qr]{22}z"});
}

/** Random vocabularies over corpora of short haystacks among long ones, and a corpus past a segment
 *  of every vendor, whose carry hands the next segment where a straddling haystack resumes. */
inline void check_regex_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    static char const *const pool[] = {
        "a+",    "ab|ba",  "[abc]{2,4}", "\\bab\\b", "a*",   "(?:ab)+c?",          "[^a ]+", "\"[^\"]*\"",
        "^.*a$", "(?m)^b", "a.{0,6}b",   "\\d+",     "c\\s", "\xD0\xB6+|\xC3\xA9", ".",      "(a|ab)(c|bcd)"};
    std::vector<std::vector<std::string>> const alphabets {
        {"a", "b"},
        {"a", "b", "c", " ", "\n", "\""},                            // " " is one literal
        {"a", "b", "0", " ", "\xD0\xB6", "\xC3\xA9", "\n", "\x80"}}; // " " is one literal
    for (std::size_t round = 0; round != scaled_iterations(16); ++round) {
        std::vector<std::string> patterns, haystacks;
        for (std::size_t index = 0; index != 1 + round % 4; ++index)
            patterns.push_back(pool[generator() % (sizeof(pool) / sizeof(pool[0]))]);
        std::vector<std::string> const &alphabet = alphabets[round % alphabets.size()];
        for (std::size_t index = 0; index != 1 + round % 40; ++index)
            haystacks.push_back(random_string(generator, generator() % 64, alphabet));
        for (std::size_t index = 0; index != round % 3; ++index)
            haystacks.push_back(random_string(generator, 4096 + generator() % 60000, alphabet));
        end_off_word_(haystacks);
        check_regex_against_serial_(backend, haystacks, patterns);
    }

    // Uncased matches start on every rune of multi-rune folds: `ß` folds to "ss", the `ffi`
    // ligature to "ffi", `ΐ` to iota and two combining marks, and `İ` to "i" and a dot above.
    std::vector<std::string> const folds {
        "\xC3\x9F", "\xEF\xAC\x83", "\xCE\x90", "\xC4\xB0", "s", "t", "f", "i", "x", "a", " ", "\xCC\x81"};
    std::vector<std::string> multi_rune;
    for (std::size_t index = 0; index != 6; ++index)
        multi_rune.push_back(random_string(generator, index % 2 ? 4096 : 16, folds));
    for (std::vector<std::string> const &vocabulary :
         std::vector<std::vector<std::string>> {{"(s)(t)", "(f)(i)", "(i)(x|a)"},
                                                {"\xCC\x88(\xCC\x81)", "(\xCC\x81)(a?)", "(\xCC\x87)(x)"},
                                                {"(s+)(t?)", "(?<rest>f+)(i)", "(i)(\xCC\x87|\xCC\x88)"}})
        check_regex_against_serial_(backend, multi_rune, vocabulary, sz_uncased_k);

    // Segments span a power of two of slots on every vendor, 2^22 on Metal and 2^24 on an H100, a
    // slot per byte and one per haystack ahead of its bytes. At every power from 2^20 on, a quoted
    // line alternately ends exactly at that edge or crosses it, so any vendor's first two edges
    // see both, each followed by an empty match where it ends, which the carry from the segment
    // before must refuse.
    std::string const prefix(100, 'a');
    std::string haystack = random_string(generator, ((std::size_t)1 << 26) + 4096, "abcdefgh ");
    for (std::size_t offset = 997; offset < haystack.size(); offset += 10007) haystack[offset] = '7';
    std::size_t const first_slot = prefix.size() + 1;
    for (std::size_t power = 20; power <= 26; ++power) {
        std::size_t const edge = ((std::size_t)1 << power) - first_slot;
        if (power % 2) haystack[edge - 40] = '"', haystack[edge + 40] = '"', haystack[edge + 41] = '\n';
        else haystack[edge - 50] = '"', haystack[edge - 2] = '"', haystack[edge - 1] = '\n';
    }
    check_regex_against_serial_(backend, {prefix, haystack, "\"x\""}, {"\"[^\"]*\"\n?", "(?m)^", "[0-9]+"});

    // Short haystacks past every backend's window keep each group inside its segment's, so their
    // captures skip the window's reads; the longest sits where the last block of its search ends.
    std::size_t const shorts = ((std::size_t)1 << 16) + 100, longer = ((std::size_t)1 << 16) + 37;
    std::vector<std::string> many;
    std::vector<regex_span_t> many_spans;
    for (std::size_t index = 0; index != shorts; ++index) {
        std::string line(index == longer ? (std::size_t)1 << 16 : 1028, 'a');
        line[100] = 'q', line[line.size() - 50] = '1';
        many_spans.push_back({100, line.size() - 149, 101, line.size() - 151});
        many.push_back(line);
    }
    device_corpus_t const many_corpus(backend.runtime, many);
    pinned_strings_t const many_vocabulary = staged_(backend.runtime, {"q(a*)1"});
    regex_device_engines_t many_engines(many_vocabulary, backend, sz_cased_k);
    check_regex_spans_(backend, many_corpus, many_engines, many_spans);
}

/** Uncased walks of later runes of multi-rune folds past every backend's window, which pause at
 *  its end and retry in the next. */
inline void check_regex_device_retries_(split_mix_generator_t &generator, auto const &backend) {
    // An uncased match starts on the second rune of `ß` and runs past every backend's window to a
    // `#`, then one starts on the third rune of the `ffi` ligature, whose second rune walks to the
    // haystack's end and fails.
    std::string span = random_string(generator, ((std::size_t)1 << 26) + 4096, "abcdefgh ");
    for (std::size_t offset = 1 << 16; offset < span.size(); offset += 1 << 16)
        span[offset] = static_cast<char>('0' + offset % 7);
    std::size_t const ligature = ((std::size_t)1 << 25) + (1 << 16) + 100;
    span[span.size() - 7] = '9', span[ligature - 50] = '#';
    span.replace(100, 2, "\xC3\x9F"), span.replace(ligature, 3, "\xEF\xAC\x83");
    device_corpus_t const spans(backend.runtime, {"\xC3\x9F" "1", span}); // "\x9F1" is one escape
    pinned_strings_t const spans_vocabulary = staged_(backend.runtime, {"fi[^s#]*z", "[si][^s#]*(?<=\\d)"});
    regex_device_engines_t spans_engines(spans_vocabulary, backend, sz_uncased_k);
    check_regex_searches_against_serial_(backend, spans, spans_engines);
}

/** A group spanning a haystack past every backend's window, its lookbehind reading digits spread
 *  through it, so its captures compose over many windows; a counted repetition lets a chunk enter
 *  in many threads. A group longer than a chunk opens in the same window ahead of it and ends
 *  there, so the two compose side by side until the second runs on alone. */
inline void check_regex_device_spans_(auto const &backend) {
    std::string ahead((std::size_t)1 << 16, 'a');
    ahead[100] = 'q', ahead[ahead.size() - 10] = '7';
    // The groups sit in the last, partial block of the longest-haystack search, which must count
    // them for the window's read to happen.
    std::vector<std::string> haystacks(((std::size_t)1 << 16) + 36);
    haystacks.push_back(ahead);
    haystacks.push_back(regex_spanning_haystack_());
    std::vector<regex_span_t> spans(((std::size_t)1 << 16) + 100);
    // Both long matches run from the `q` at byte 100 to the digit 10 bytes before their end
    for (std::size_t const index : {haystacks.size() - 2, haystacks.size() - 1})
        spans[index] = {100, haystacks[index].size() - 109, 101, haystacks[index].size() - 110};
    haystacks.resize(spans.size());
    haystacks.back() = "q1 xq";
    spans.back() = {0, 2, 1, 1};
    device_corpus_t const corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime, {"(?s)q(.{0,4}.*)(?<=\\d)"});
    regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
    check_regex_spans_(backend, corpus, engines, spans);
}

/** The uncased group of @c check_regex_device_spans_ without the counted repetition. */
inline void check_regex_device_uncased_spans_(auto const &backend) {
    std::string const spanning = regex_spanning_haystack_();
    device_corpus_t const corpus(backend.runtime, {spanning, "Q1 xq"});
    pinned_strings_t const vocabulary = staged_(backend.runtime, {"(?s)q(.*)(?<=\\d)"});
    regex_device_engines_t engines(vocabulary, backend, sz_uncased_k);
    check_regex_spans_(backend, corpus, engines,
                       {{100, spanning.size() - 109, 101, spanning.size() - 110}, {0, 2, 1, 1}});
}

/** End walks of an engine without forward rows past every backend's first window, which park at
 *  the chunk grid's edges and walk on as leaders over the rest of their haystack, among
 *  lookarounds the PikeVM alone runs. */
inline void check_regex_device_pike_ends_(auto const &backend) {
    // A haystack ahead of the long one, which the second window's lookup must skip.
    device_corpus_t const corpus(backend.runtime, {"q2", regex_spanning_haystack_(), "q1 xq"});
    pinned_strings_t const vocabulary = staged_(
        backend.runtime, {"(?s)q.*(?<=\\d)", "(?<=#)\\w+", "\\w+(?=:)", "(?<=\")[^\"]+(?=\")", "(?<=\\$)[0-9]+",
                          "[0-9]+(?=%)", "(?<![A-Za-z])[A-Z]{2,}(?![a-z])"});
    regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
    check_regex_searches_against_serial_(backend, corpus, engines);

    // A single start still needs space to park its walk and resume it at a chunk boundary.
    device_corpus_t const single(backend.runtime, {"q" + std::string(8192, 'a') + "7"});
    regex_device_engines_t budgeted(vocabulary, backend, sz_cased_k, 1);
    check_regex_searches_against_serial_(backend, single, budgeted);
}

/** A haystack of words, at least @p length bytes, quoted from a quarter of it to three quarters,
 *  between thousands of empty and few-byte ones. */
inline std::vector<std::string> regex_unbalanced_haystacks_(split_mix_generator_t &generator, std::size_t length) {
    std::vector<std::string> const words {"lorem",
                                          "ipsum",
                                          " ",
                                          " ",
                                          "\n",
                                          "Hello",
                                          "World",
                                          "42",
                                          "2026",
                                          "x",
                                          "q",
                                          "abc",
                                          "y_z",
                                          "Strasse",
                                          "stra\xC3\x9F" "e",      // "\x9Fe" is one escape
                                          "\xE2\x84\xAA" "elvin"}; // "\xAAe" is one escape
    std::string haystack;
    while (haystack.size() < length) haystack += words[generator() % words.size()];
    haystack[haystack.size() / 4] = '"', haystack[haystack.size() / 4 * 3] = '"';
    std::vector<std::string> haystacks;
    for (std::size_t index = 0; index != 4096; ++index) {
        if (index == 2048) haystacks.push_back(haystack);
        haystacks.push_back(random_string(generator, generator() % 8, "aq\"x1 "));
    }
    return haystacks;
}

/**
 *  @brief One unbalanced batch per kind of engine: a haystack of a mebibyte per unit of
 *      @c STRINGZILLA_SCALE between thousands of empty and few-byte ones.
 *
 *  Half of that haystack is one quoted span that the start-finding walk, the end walks and the
 *  lookaround passes all carry across thousands of chunks. The kinds are a cased DFA, an uncased
 *  one, position sets for the starts, lookarounds ahead of the span, inside it, and before digits
 *  as DFA columns, and five of them, more than the columns hold, on positions and the PikeVM;
 *  @c check_regex_device_pike_batch_ takes the PikeVM for the ends. The serial walks that check
 *  them cost most of the time, so the haystack crosses a segment only from a scale of 8 on Metal
 *  and 32 on an H100. A last batch holds a haystack of 9 MiB per unit of scale, whose end walks
 *  outlive their first window of two segments and finish in the second: on Metal at the default
 *  scale, on an H100 from a scale of 4.
 */
inline void check_regex_device_unbalanced_(split_mix_generator_t &generator, auto const &backend) {
    std::vector<std::string> const haystacks = regex_unbalanced_haystacks_(
        generator, scaled_iterations((std::size_t)1 << 20) + 4096);
    check_regex_against_serial_(backend, haystacks, {"\"[^\"]*\"", "[0-9]+", "\\b[A-Z][a-z]+\\b"});
    check_regex_against_serial_(backend, haystacks, {"\"[^\"]*\"", "stra(ss|\xC3\x9F)e", "\\bk[a-z]+"}, sz_uncased_k);
    check_regex_against_serial_(backend, haystacks, {"\"[^\"]*\"", "x.{16}[0-9]"});
    check_regex_against_serial_(backend, haystacks, {"(?<=\"[^\"]*)q", "x(?=[^\"]*\")", "\\d+(?!\\d)"});
    check_regex_against_serial_(backend, haystacks,
                                {"(?<=\"[^\"]*)q", "x(?=[^\"]*\")", "\\d+(?!\\d)", "(?<!\\w)[A-Z]", "z(?=\\s)"});

    // The first `q` opens a walk that no byte kills, matching up to digits spread through the
    // haystack and one near its end, so it pauses at the window's end and resumes in the next one;
    // whitespace runs test a lookahead too.
    std::string sliding = random_string(generator, scaled_iterations((std::size_t)9 << 20) + 4096, "abcdefgh \n");
    sliding[100] = 'q', sliding[sliding.size() - 7] = '9';
    for (std::size_t offset = 1 << 16; offset < sliding.size(); offset += 1 << 16)
        sliding[offset] = static_cast<char>('0' + offset % 7);
    std::vector<std::string> sliding_batch;
    for (std::size_t index = 0; index != 1024; ++index) {
        if (index == 512) sliding_batch.push_back(sliding);
        sliding_batch.push_back(random_string(generator, generator() % 8, "q1 \n"));
    }
    check_regex_against_serial_(backend, sliding_batch, {"(?s)q.*(?<=\\d)", "\\s+(?!\\S)"});
}

/** Lookarounds of either direction, one stepping its body's DFA and one too wide for a DFA, then
 *  groups, over a haystack spanning several segments of every backend here, its quoted span
 *  crossing them, so each flow hands its sets from one segment to the next and the rewrites and
 *  rows carry across their edges, against serial's. */
inline void check_regex_device_segments_(split_mix_generator_t &generator, auto const &backend) {
    std::string haystack = random_string(generator, ((std::size_t)1 << 25) + 4096, "abcdefgh ,");
    for (std::size_t offset = 0; offset + 4096 <= haystack.size(); offset += 4096)
        haystack[offset + 100] = 'q', haystack[offset + 1000] = 'x', haystack.replace(offset + 2000, 6, "oab42c");
    haystack[haystack.size() / 4] = '"', haystack[haystack.size() / 4 * 3] = '"';
    std::vector<std::string> const haystacks {"q\"x", haystack, "oa42"};
    device_corpus_t const corpus(backend.runtime, haystacks);
    pinned_strings_t const vocabulary = staged_(backend.runtime,
                                                {"(?<=\"[^\"]*)q", "x(?=[^\"]*\")", "(?<=o[a-z ]{0,300})42"});
    regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
    check_regex_searches_against_serial_(backend, corpus, engines);
    check_regex_against_serial_(backend, haystacks, {"(q)([a-h]*)", "o([a-z]+)(42)"});
}

/** The unbalanced batch whose counted repetition leaves the ends to a PikeVM, every candidate
 *  walking far: its finds and counts at a mebibyte per unit of @c STRINGZILLA_SCALE, and every
 *  verb at a quarter of that. */
inline void check_regex_device_pike_batch_(split_mix_generator_t &generator, auto const &backend) {
    std::vector<std::string> const patterns {"\"[^\"]*\"", "(?:[a-c ]{1,14}.{0,13}\\s)*a"};
    device_corpus_t const corpus(
        backend.runtime, regex_unbalanced_haystacks_(generator, scaled_iterations((std::size_t)1 << 20) + 4096));
    pinned_strings_t const vocabulary = staged_(backend.runtime, patterns);
    regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
    check_regex_searches_against_serial_(backend, corpus, engines);
    check_regex_against_serial_(
        backend, regex_unbalanced_haystacks_(generator, scaled_iterations((std::size_t)1 << 18)), patterns);
}

/** What the device verbs refuse before any launch: outputs or a workspace a kernel cannot reach, a
 *  null overflow word, a null or misaligned workspace or one short of a block's worth of chunks, a
 *  zero stride, and replacements or a pattern the vocabulary lacks; and a workspace one byte short
 *  of the reported size, which spans half the slots and reports the rest in the overflow word. */
inline void check_regex_device_safety_(auto const &backend) {
    sz_stream_t const stream = backend.runtime.stream;
    device_corpus_t corpus(backend.runtime, {"abcdabcd"});
    pinned_strings_t const vocabulary = staged_(backend.runtime, {"ab", "cd"});
    regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
    regex_device_workspace_t workspace(backend, engines.device, corpus);
    sz_strings_view_t const device_tape = corpus.device;
    auto const counts_into = [&](sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow, void *block,
                                 sz_size_t bytes) {
        return backend.regex_counts(&engines.device, &device_tape, counts, counts_stride, overflow, block, bytes,
                                    stream);
    };

    std::vector<sz_size_t> host_counts(1, 0);
    expect_equal(
        counts_into(host_counts.data(), sizeof(sz_size_t), workspace.word(), workspace.block.get(), workspace.bytes),
        sz_device_memory_mismatch_k);
    if (backend.regex_contains) {
        std::vector<sz_u1x8_t> host_contained(1, 0);
        sz_strings_view_t const empty {};
        expect_equal(backend.regex_contains(&engines.device, &device_tape, host_contained.data(), workspace.word(),
                                            workspace.block.get(), workspace.bytes, stream),
                     sz_device_memory_mismatch_k);
        expect_equal(backend.regex_contains(&engines.device, &empty, nullptr, workspace.word(), workspace.block.get(),
                                            workspace.bytes, stream),
                     sz_success_k);
    }
    pinned_vector<sz_size_t> counts = filled_vector(1, STRINGZILLA_SIZE_MAX,
                                                    pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(counts_into(counts.data(), 0, workspace.word(), workspace.block.get(), workspace.bytes),
                 sz_unexpected_dimensions_k);

    // A GPU verb takes no null stream.
    expect_equal(backend.regex_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t), workspace.word(),
                                      workspace.block.get(), workspace.bytes, nullptr),
                 sz_missing_gpu_k);

    // The workspace and the overflow word are refused as the outputs are, and nothing is launched.
    join_(backend.runtime, stream);
    workspace.overflow[0] = STRINGZILLA_SIZE_MAX;
    std::vector<sz_byte_t> pageable(workspace.bytes);
    std::vector<sz_size_t> pageable_overflow(1, 0);
    device_corpus_t const long_corpus(backend.runtime, {std::string(100000, 'a')});
    regex_device_workspace_t const padded(backend, engines.device, long_corpus);
    expect_true(padded.bytes >= workspace.bytes + sizeof(sz_size_t));
    for (auto const &[block, bytes, overflow, refusal] :
         {std::tuple<void *, sz_size_t, sz_size_t *, sz_status_t> {workspace.block.get(), workspace.bytes - 1,
                                                                   workspace.word(), sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_size_t *, sz_status_t> {nullptr, workspace.bytes, workspace.word(),
                                                                   sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_size_t *, sz_status_t> {padded.block.get() + sizeof(sz_size_t),
                                                                   workspace.bytes, workspace.word(), sz_misaligned_k},
          std::tuple<void *, sz_size_t, sz_size_t *, sz_status_t> {workspace.block.get(), workspace.bytes, nullptr,
                                                                   sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_size_t *, sz_status_t> {pageable.data(), workspace.bytes, workspace.word(),
                                                                   sz_device_memory_mismatch_k},
          std::tuple<void *, sz_size_t, sz_size_t *, sz_status_t> {
              workspace.block.get(), workspace.bytes, pageable_overflow.data(), sz_device_memory_mismatch_k}})
        expect_equal(counts_into(counts.data(), sizeof(sz_size_t), overflow, block, bytes), refusal);
    join_(backend.runtime, stream);
    expect_equal(counts[0], STRINGZILLA_SIZE_MAX);
    expect_equal(workspace.overflow[0], STRINGZILLA_SIZE_MAX);

    // A byte less than the fastest size fits only the first block of chunks.
    std::string const long_haystack(20000, 'a');
    device_corpus_t const longer(backend.runtime, {long_haystack});
    regex_device_workspace_t sized(backend, engines.device, longer);
    sz_size_t missing_positions = 0;
    for (sz_size_t const bytes : {sized.bytes, sized.bytes - 1}) {
        expect_equal(backend.regex_counts(&engines.device, &longer.device, counts.data(), sizeof(sz_size_t),
                                          sized.word(), sized.block.get(), bytes, stream),
                     sz_success_k);
        join_(backend.runtime, stream);
        if (bytes == sized.bytes) expect_equal(sized.overflow[0], 0u);
        else missing_positions = sized.overflow[0];
    }
    expect_true(missing_positions > 0 && missing_positions <= long_haystack.size());
    sz_size_t const block_positions = long_haystack.size() + 1 - missing_positions;

    // The end of one haystack takes the last position in the block.
    sz_workspace_t full {}, larger {};
    expect_equal(backend.regex_workspace(&engines.device, 1, block_positions - 1, &full, stream), sz_success_k);
    expect_equal(backend.regex_workspace(&engines.device, 1, block_positions, &larger, stream), sz_success_k);
    regex_device_workspace_t smallest(backend, engines.device, longer, &sz_workspace_shape_t::smallest_bytes);
    expect_equal(backend.regex_counts(&engines.device, &longer.device, counts.data(), sizeof(sz_size_t),
                                      smallest.word(), smallest.block.get(), smallest.bytes - 1, stream),
                 sz_unexpected_dimensions_k);
    expect_equal(backend.regex_counts(&engines.device, &longer.device, counts.data(), sizeof(sz_size_t),
                                      smallest.word(), smallest.block.get(), smallest.bytes, stream),
                 sz_success_k);
    join_(backend.runtime, stream);
    expect_equal(smallest.overflow[0], missing_positions);
    expect_equal(full.device.fastest_bytes, smallest.bytes);
    expect_equal(larger.device.fastest_bytes, sized.bytes);

    sz_strings_view_t const empty {};
    expect_equal(backend.regex_counts(&engines.device, &empty, nullptr, sizeof(sz_size_t), smallest.word(),
                                      smallest.block.get(), smallest.bytes - 1, stream),
                 sz_unexpected_dimensions_k);

    // Leave room for the haystack end when testing lengths past the segment limit.
    sz_size_t const maximum_bytes = STRINGZILLA_SIZE_MAX - 1;
    sz_workspace_t capped {}, beyond {};
    expect_equal(backend.regex_workspace(&engines.device, 1, maximum_bytes / 2, &capped, stream), sz_success_k);
    expect_equal(backend.regex_workspace(&engines.device, 1, maximum_bytes, &beyond, stream), sz_success_k);
    expect_true(capped.device.fastest_bytes > sized.bytes);
    expect_equal(beyond.device.fastest_bytes, capped.device.fastest_bytes);

    // An engine whose matches budget holds fewer starts than a segment marks overflows by the rest.
    {
        pinned_strings_t const single = staged_(backend.runtime, {"a"});
        sz_strings_view_t const single_patterns = single.view().raw;
        sz_regex_engine_t budgeted {};
        expect_equal(backend.regex_init(&budgeted, &single_patterns, sz_cased_k, 64, nullptr, nullptr, stream),
                     sz_success_k);
        device_corpus_t const many(backend.runtime, {std::string(1000, 'a')});
        regex_device_workspace_t budget_workspace(backend, budgeted, many);
        expect_equal(
            backend.regex_counts(&budgeted, &many.device, counts.data(), sizeof(sz_size_t), budget_workspace.word(),
                                 budget_workspace.block.get(), budget_workspace.bytes, stream),
            sz_success_k);
        join_(backend.runtime, stream);
        expect_equal(budget_workspace.overflow[0], 1000 - 64);
        sz_regex_engine_free(&budgeted, stream);
    }

    // A budget leaving 1 modulo 4 candidates keeps the chain's arrays clear of the kept flags, so a
    // segment marking all of them, the first few matching nothing, stores every match.
    {
        std::vector<std::string> pairs(5, "a");
        pairs.resize(5 + 60, "ab");
        device_corpus_t const full(backend.runtime, pairs);
        pinned_strings_t const pair = staged_(backend.runtime, {"ab"});
        regex_device_engines_t budgeted(pair, backend, sz_cased_k, 5 + 60);
        check_regex_searches_against_serial_(backend, full, budgeted);
    }

    // One replacement per pattern, and a vocabulary pattern to extract, or nothing is launched.
    device_corpus_t replacements(backend.runtime, {"x"});
    sz_strings_view_t const device_replacements = replacements.device;
    pinned_vector<sz_size_t> offsets = filled_vector(2, STRINGZILLA_SIZE_MAX,
                                                     pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.regex_replace(&engines.device, &device_tape, &device_replacements, nullptr, 0, offsets.data(),
                                       workspace.word(), workspace.block.get(), workspace.bytes, stream),
                 sz_unexpected_dimensions_k);
    expect_equal(backend.regex_extract(&engines.device, &device_tape, 2, nullptr, 0, offsets.data(), workspace.word(),
                                       workspace.block.get(), workspace.bytes, stream),
                 sz_unexpected_dimensions_k);
    expect_true(offsets[0] == STRINGZILLA_SIZE_MAX && offsets[1] == STRINGZILLA_SIZE_MAX);
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

#if STRINGZILLA_ARCH_CUDA_

/** Warmed counts and finds of one const engine from two threads on two streams, each in its own
 *  workspace, that allocate, wait and read back nothing, for a DFA vocabulary with a lookaround
 *  and for one whose ends run the PikeVM, then counts written to plain device memory and counts
 *  written through a queue the caller owns. */
inline void check_regex_device_warmed_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    stream_t const second(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    std::vector<std::string> haystacks;
    for (std::size_t index = 0; index != 300; ++index)
        haystacks.push_back(index % 50 ? "Hello World $42 and 7 q" + std::to_string(index)
                                       : std::string(70000 + index, 'a') + " $123 Tail");
    device_corpus_t const corpus(backend.runtime, haystacks);
    std::size_t const count = haystacks.size();
    for (std::vector<std::string> const &patterns :
         std::vector<std::vector<std::string>> {{"[0-9]+", "\\b[A-Z][a-z]+\\b", "(?<=\\$)[0-9]+"},
                                                {regex_past_forward_budget_k, "q[0-9]+", "(?<=\\$)[0-9]+"}}) {
        pinned_strings_t const vocabulary = staged_(backend.runtime, patterns);
        regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
        regex_device_workspace_t workspace(backend, engines.device, corpus), other(backend, engines.device, corpus);
        pinned_vector<sz_size_t> counts = filled_vector(count, 0, pinned_allocator_<sz_size_t>(backend.runtime)),
                                 other_counts = filled_vector(count, 1, pinned_allocator_<sz_size_t>(backend.runtime)),
                                 offsets = filled_vector(count + 1, 0, pinned_allocator_<sz_size_t>(backend.runtime)),
                                 other_offsets = filled_vector(count + 1, 1,
                                                               pinned_allocator_<sz_size_t>(backend.runtime));
        auto const rounds = [&](std::size_t repeats, sz_stream_t stream, regex_device_workspace_t &own,
                                std::span<sz_size_t> output, std::span<sz_size_t> boundaries) {
            for (std::size_t round = 0; round != repeats; ++round) {
                expect_equal(backend.regex_counts(&engines.device, &corpus.device, output.data(), sizeof(sz_size_t),
                                                  own.word(), own.block.get(), own.bytes, stream),
                             sz_success_k);
                expect_equal(backend.regex_search(&engines.device, &corpus.device, nullptr, 0, boundaries.data(),
                                                  own.word(), own.block.get(), own.bytes, stream),
                             sz_success_k);
            }
        };
        rounds(1, queue, workspace, counts, offsets);
        join_(backend.runtime, queue);
        rounds(1, second.handle, other, other_counts, other_offsets);
        join_(backend.runtime, queue), join_(backend.runtime, second.handle);
        std::size_t allocations = 0, waits = 0, readbacks = 0;
        {
            execution_tracer_t tracer;
            if (tracer.status != CUPTI_SUCCESS) fail_backend_(backend.name, "CUPTI cannot trace the warmed calls");
            std::thread thread([&] { rounds(3, second.handle, other, other_counts, other_offsets); });
            rounds(3, queue, workspace, counts, offsets);
            thread.join();
            allocations = tracer.allocations, waits = tracer.waits, readbacks = tracer.readbacks;
        }
        join_(backend.runtime, queue), join_(backend.runtime, second.handle);
        if (allocations + waits + readbacks)
            fail_backend_(backend.name, fmt::format("warmed regex calls took {} allocations, {} waits, {} readbacks",
                                                    allocations, waits, readbacks)
                                            .c_str());
        expect_true(std::equal(counts.begin(), counts.end(), other_counts.begin()));
        expect_true(std::equal(offsets.begin(), offsets.end(), other_offsets.begin()));
        expect_true(workspace.overflow[0] == 0 && other.overflow[0] == 0);

        // A workspace and an output in plain device memory are accepted, and the counts land there.
        sz_allocator_t device {};
        expect_equal(sz_allocator_init_device_best(&device, backend.runtime.capabilities), sz_success_k);
        void *const device_block = device.allocate(workspace.bytes, device.handle, queue);
        auto *const device_counts = static_cast<sz_size_t *>(
            device.allocate(count * sizeof(sz_size_t), device.handle, queue));
        expect_true(device_only_(device_counts) && (!workspace.bytes || device_only_(device_block)));
        expect_equal(backend.regex_counts(&engines.device, &corpus.device, device_counts, sizeof(sz_size_t),
                                          workspace.word(), device_block, workspace.bytes, queue),
                     sz_success_k);
        // The copy verb lands them in pinned memory behind the counts, readable after one join.
        pinned_vector<sz_size_t> landed = filled_vector(count, 7, pinned_allocator_<sz_size_t>(backend.runtime));
        expect_equal(sz_memory_copy_best(landed.data(), device_counts, count * sizeof(sz_size_t),
                                         backend.runtime.capabilities, queue),
                     sz_success_k);
        join_(backend.runtime, queue);
        expect_true(std::equal(landed.begin(), landed.end(), counts.begin()));

        pinned_vector<sz_size_t> adopted_counts = filled_vector(count, 7,
                                                                pinned_allocator_<sz_size_t>(backend.runtime));
        with_adopted_queue_(backend.runtime, [&](cudaStream_t, sz_stream_t adopted) {
            expect_equal(backend.regex_counts(&engines.device, &corpus.device, adopted_counts.data(), sizeof(sz_size_t),
                                              workspace.word(), workspace.block.get(), workspace.bytes, adopted),
                         sz_success_k);
            join_(backend.runtime, adopted);
        });
        expect_true(std::equal(adopted_counts.begin(), adopted_counts.end(), counts.begin()));
        device.free(device_counts, count * sizeof(sz_size_t), device.handle, queue);
        device.free(device_block, workspace.bytes, device.handle, queue);
    }
}

#endif // STRINGZILLA_ARCH_CUDA_

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

/** One counts call per vocabulary captured on a caller-owned queue, which holds kernels and
 *  memsets alone and replays to the counts a plain call writes. */
inline void check_regex_device_replay_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    std::vector<std::string> haystacks;
    for (std::size_t index = 0; index != 300; ++index)
        haystacks.push_back(index % 50 ? "Hello World $42 and 7 q" + std::to_string(index)
                                       : std::string(70000 + index, 'a') + " $123 Tail");
    device_corpus_t const corpus(backend.runtime, haystacks);
    std::size_t const count = haystacks.size();
    for (std::vector<std::string> const &patterns :
         std::vector<std::vector<std::string>> {{"[0-9]+", "\\b[A-Z][a-z]+\\b", "(?<=\\$)[0-9]+"},
                                                {regex_past_forward_budget_k, "q[0-9]+", "(?<=\\$)[0-9]+"}}) {
        pinned_strings_t const vocabulary = staged_(backend.runtime, patterns);
        regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
        regex_device_workspace_t workspace(backend, engines.device, corpus);
        pinned_vector<sz_size_t> counts = filled_vector(count, 0, pinned_allocator_<sz_size_t>(backend.runtime)),
                                 replayed = filled_vector(count, 7, pinned_allocator_<sz_size_t>(backend.runtime));
        auto const count_on = [&](sz_size_t *output, sz_stream_t stream) {
            return backend.regex_counts(&engines.device, &corpus.device, output, sizeof(sz_size_t), workspace.word(),
                                        workspace.block.get(), workspace.bytes, stream);
        };
        expect_equal(count_on(counts.data(), queue), sz_success_k);
        join_(backend.runtime, queue);
        expect_equal(workspace.overflow[0], 0);
        workspace.overflow[0] = STRINGZILLA_SIZE_MAX;
        check_graph_replay_(backend.runtime, [&](sz_stream_t adopted) { return count_on(replayed.data(), adopted); });
        expect_equal(workspace.overflow[0], 0);
        expect_true(std::equal(replayed.begin(), replayed.end(), counts.begin()));
    }
}

#endif

/** Two threads counting on two queues of one device at once with one const engine, each in its own
 *  workspace and joining only its own queue, against serial. */
inline void check_regex_device_threads_(auto const &backend) {
    sz_stream_t const queue = backend.runtime.stream;
    stream_t const second(backend.runtime.selected.ordinal, backend.runtime.init, backend.runtime.free);
    std::vector<std::string> forward, reversed;
    for (std::size_t index = 0; index != 2000; ++index)
        forward.push_back(index % 97 ? "id " + std::to_string(index * 7919) + " Name x"
                                     : std::string(20000, 'b') + "9");
    reversed.assign(forward.rbegin(), forward.rend());
    device_corpus_t const forward_corpus(backend.runtime, forward), reversed_corpus(backend.runtime, reversed);
    pinned_strings_t const vocabulary = staged_(backend.runtime, {"[0-9]+", "\\b[A-Z][a-z]+\\b"});
    regex_device_engines_t engines(vocabulary, backend, sz_cased_k);
    auto const serial_counts = [&](device_corpus_t const &corpus) {
        sz_strings_view_t const tape = corpus.pinned.view().raw;
        regex_workspace_t host_workspace(regex_serial_.workspace, &engines.host, views_of_(corpus.pinned));
        std::vector<sz_size_t> expected(tape.count);
        expect_equal(
            regex_serial_.counts(&engines.host, &tape, expected.data(), sizeof(sz_size_t), &host_workspace.overflow,
                                 host_workspace.data(), host_workspace.bytes(), nullptr),
            sz_success_k);
        return expected;
    };
    std::vector<sz_size_t> const forward_expected = serial_counts(forward_corpus),
                                 reversed_expected = serial_counts(reversed_corpus);
    regex_device_workspace_t workspace(backend, engines.device, forward_corpus),
        other(backend, engines.device, reversed_corpus);
    pinned_vector<sz_size_t> counts = filled_vector(forward.size(), 0, pinned_allocator_<sz_size_t>(backend.runtime)),
                             other_counts = filled_vector(reversed.size(), 0,
                                                          pinned_allocator_<sz_size_t>(backend.runtime));
    auto const round = [&](sz_stream_t stream, device_corpus_t const &corpus, regex_device_workspace_t &own,
                           sz_size_t *output, std::vector<sz_size_t> const &expected) {
        expect_equal(backend.regex_counts(&engines.device, &corpus.device, output, sizeof(sz_size_t), own.word(),
                                          own.block.get(), own.bytes, stream),
                     sz_success_k);
        join_(backend.runtime, stream);
        if (own.overflow[0] || !std::equal(expected.begin(), expected.end(), output))
            fail_backend_(backend.name, "concurrent regex counts of one engine differ from serial");
    };
    join_(backend.runtime, queue);
    std::thread thread([&] { round(second.handle, reversed_corpus, other, other_counts.data(), reversed_expected); });
    round(queue, forward_corpus, workspace, counts.data(), forward_expected);
    thread.join();
}

#pragma endregion Regex Checks

#pragma region Subdocuments Checks

/** One vocabulary of paths compiled twice: for the host and for @c stream 's device. */
struct subdocuments_device_engines_t {

    /** What the serial oracle's engine is built from. */
    handle_checked_heap_t heap;

    /** The serial oracle's engine, in plain host memory. */
    sz_subdocuments_engine_t host {};

    /** The device's engine, in pinned memory, as the host builds it and reads it on every call. */
    sz_subdocuments_engine_t device {};
    sz_stream_t stream;

    subdocuments_device_engines_t(pinned_strings_t const &vocabulary, auto const &backend,
                                  sz_subdocuments_format_t format)
        : stream(backend.runtime.stream) {
        sz_strings_view_t const paths = vocabulary.view().raw;
        expect_equal(subdocuments_serial_.init(&host, &paths, format, sz_subdocuments_options_none_k, nullptr,
                                               &heap.allocator, nullptr),
                     sz_success_k);
        expect_equal(backend.subdocuments_init(&device, &paths, format, sz_subdocuments_options_none_k, nullptr,
                                               nullptr, backend.runtime.stream),
                     sz_success_k);
    }
    subdocuments_device_engines_t(subdocuments_device_engines_t const &) = delete;
    subdocuments_device_engines_t &operator=(subdocuments_device_engines_t const &) = delete;
    ~subdocuments_device_engines_t() noexcept { reset(); }
    void reset() noexcept {
        sz_subdocuments_engine_free(&device, stream);
        sz_subdocuments_engine_free(&host, nullptr);
    }
};

/** A device workspace of the @p size, fastest by default, @p backend reports for @p engine over up
 *  to @p count documents of @p documents_bytes, and the pinned malformed-index and overflow words,
 *  which every device call writes in its stream's order. */
struct subdocuments_device_workspace_t {
    sz_size_t bytes = 0;
    std::unique_ptr<char, device_block_release_t> block;
    pinned_vector<sz_size_t> words;

    subdocuments_device_workspace_t(auto const &backend, sz_subdocuments_engine_t const &engine, sz_size_t count,
                                    sz_size_t documents_bytes,
                                    sz_size_t sz_workspace_shape_t::*size = &sz_workspace_shape_t::fastest_bytes)
        : words(filled_vector(2, STRINGZILLA_SIZE_MAX, pinned_allocator_<sz_size_t>(backend.runtime))) {
        device_policy_allocator<char> const allocator(backend.runtime.device, backend.runtime.stream);
        sz_workspace_t needed {};
        expect_equal(backend.subdocuments_workspace(&engine, count, documents_bytes, &needed, backend.runtime.stream),
                     sz_success_k);
        expect_true(needed.device.smallest_bytes <= needed.device.fastest_bytes);
        bytes = needed.device.*size;
        block = {allocator.allocate(bytes), {allocator, bytes}};
    }
    sz_size_t *malformed() noexcept { return words.data(); }
    sz_size_t *overflow() noexcept { return words.data() + 1; }
};

/** The device's boundaries, matches and counts against serial's, every match in order, under a
 *  capacity holding them all and one holding half, each call in a workspace of exactly the bytes
 *  the device reports and leaving no overflow; or, for a malformed corpus, the same document in
 *  the malformed-index word, which a device writes in stream order rather than refusing. */
inline void check_subdocuments_against_serial_(auto const &backend, std::vector<std::string> const &documents,
                                               std::vector<std::string> const &paths,
                                               sz_subdocuments_format_t format = sz_subdocuments_json_k) {
    device_corpus_t corpus(backend.runtime, documents);
    pinned_strings_t const vocabulary = staged_(backend.runtime, paths);
    subdocuments_device_engines_t engines(vocabulary, backend, format);
    sz_strings_view_t const pinned_tape = corpus.pinned.view().raw, device_tape = corpus.device;
    sz_stream_t const stream = backend.runtime.stream;
    std::size_t const count = documents.size();
    subdocuments_workspace_t host_workspace(subdocuments_serial_.workspace, &engines.host, &pinned_tape);
    subdocuments_device_workspace_t workspace(backend, engines.device, count, strings_bytes_(&pinned_tape));
    auto const ran_whole = [&](sz_size_t malformed_index) {
        join_(backend.runtime, stream);
        expect_equal(*workspace.malformed(), malformed_index);
        expect_equal(*workspace.overflow(), 0);
    };

    std::vector<sz_size_t> serial_offsets(count + 1, 0);
    sz_status_t const serial_status = subdocuments_serial_.search(
        &engines.host, &pinned_tape, nullptr, 0, serial_offsets.data(), &host_workspace.malformed_index,
        &host_workspace.overflow, host_workspace.data(), host_workspace.bytes, nullptr);
    if (serial_status != sz_success_k) {
        pinned_vector<sz_size_t> offsets = filled_vector(count + 1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
        expect_equal(serial_status, sz_invalid_syntax_k);
        expect_equal(backend.subdocuments_search(&engines.device, &device_tape, nullptr, 0, offsets.data(),
                                                 workspace.malformed(), workspace.overflow(), workspace.block.get(),
                                                 workspace.bytes, stream),
                     sz_success_k);
        ran_whole(host_workspace.malformed_index);
        // Device walks run whole, so contains reports what counts reports, even past a first match.
        if (backend.subdocuments_contains) {
            pinned_vector<sz_u1x8_t> contained = filled_vector(sz_size_divide_round_up(count, 8), 0,
                                                               pinned_allocator_<sz_u1x8_t>(backend.runtime));
            expect_equal(
                backend.subdocuments_contains(&engines.device, &device_tape, contained.data(), workspace.malformed(),
                                              workspace.overflow(), workspace.block.get(), workspace.bytes, stream),
                sz_success_k);
            ran_whole(host_workspace.malformed_index);
        }
        return;
    }
    std::size_t const total = serial_offsets[count];
    std::vector<sz_match_t> serial_matches(total);
    expect_equal(
        subdocuments_serial_.search(&engines.host, &pinned_tape, serial_matches.data(), total, serial_offsets.data(),
                                    &host_workspace.malformed_index, &host_workspace.overflow, host_workspace.data(),
                                    host_workspace.bytes, nullptr),
        sz_success_k);

    sz_match_t const untouched {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX};
    for (std::size_t const capacity : {total, total / 2}) {
        pinned_vector<sz_size_t> offsets = filled_vector(count + 1, STRINGZILLA_SIZE_MAX,
                                                         pinned_allocator_<sz_size_t>(backend.runtime));
        pinned_vector<sz_match_t> matches = filled_vector(total + 1, untouched,
                                                          pinned_allocator_<sz_match_t>(backend.runtime));
        expect_equal(backend.subdocuments_search(&engines.device, &device_tape, matches.data(), capacity,
                                                 offsets.data(), workspace.malformed(), workspace.overflow(),
                                                 workspace.block.get(), workspace.bytes, stream),
                     sz_success_k);
        ran_whole(count);
        for (std::size_t index = 0; index <= count; ++index) expect_equal(offsets[index], serial_offsets[index]);
        for (std::size_t index = 0; index != capacity; ++index)
            expect_true(matches[index].haystack_index == serial_matches[index].haystack_index &&
                        matches[index].needle_index == serial_matches[index].needle_index &&
                        matches[index].byte_offset == serial_matches[index].byte_offset &&
                        matches[index].byte_length == serial_matches[index].byte_length);
        for (std::size_t index = capacity; index <= total; ++index)
            expect_equal(matches[index].haystack_index, STRINGZILLA_SIZE_MAX);
    }

    pinned_vector<sz_size_t> device_counts = filled_vector(count, 0, pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, device_counts.data(), sizeof(sz_size_t),
                                             workspace.malformed(), workspace.overflow(), workspace.block.get(),
                                             workspace.bytes, stream),
                 sz_success_k);
    ran_whole(count);
    for (std::size_t index = 0; index != count; ++index)
        expect_equal(device_counts[index], serial_offsets[index + 1] - serial_offsets[index]);
    if (backend.subdocuments_contains) {
        // Device walks run whole, so a well-formed document is marked where it counts a match.
        std::vector<sz_u1x8_t> serial_contained(sz_size_divide_round_up(count, 8), 0);
        for (std::size_t index = 0; index != count; ++index)
            if (serial_offsets[index + 1] != serial_offsets[index])
                serial_contained[index >> 3] |= static_cast<sz_u1x8_t>(1u << (index & 7));
        check_contains_(backend.runtime, serial_contained, [&](sz_u1x8_t *contained) {
            return backend.subdocuments_contains(&engines.device, &device_tape, contained, workspace.malformed(),
                                                 workspace.overflow(), workspace.block.get(), workspace.bytes, stream);
        });
        expect_equal(*workspace.malformed(), count);
    }
    workspace.block.reset();
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

/** How many documents a counts call over @p documents leaves past the stacks of the smallest
 *  workspace the device reports for them, after checking that a byte less is refused, and that
 *  counts, search and contains report the @p shallow one as the serial oracle does, the search even
 *  after a call over as many @p stale documents left its counts in the workspace. */
inline sz_size_t subdocuments_device_overflow_(auto const &backend, std::vector<std::string> const &documents,
                                               std::vector<std::string> const &stale,
                                               std::vector<std::string> const &paths, std::size_t shallow) {
    device_corpus_t corpus(backend.runtime, documents), stale_corpus(backend.runtime, stale);
    pinned_strings_t const vocabulary = staged_(backend.runtime, paths);
    subdocuments_device_engines_t engines(vocabulary, backend, sz_subdocuments_json_k);
    sz_strings_view_t const device_tape = corpus.device, pinned_tape = corpus.pinned.view().raw;
    sz_stream_t const stream = backend.runtime.stream;
    std::size_t const count = documents.size();
    subdocuments_device_workspace_t workspace(backend, engines.device, count, strings_bytes_(&pinned_tape),
                                              &sz_workspace_shape_t::smallest_bytes);
    pinned_vector<sz_size_t> counts = filled_vector(count, 0, pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t),
                                             workspace.malformed(), workspace.overflow(), workspace.block.get(),
                                             workspace.bytes - 1, stream),
                 sz_unexpected_dimensions_k);
    expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t),
                                             workspace.malformed(), workspace.overflow(), workspace.block.get(),
                                             workspace.bytes, stream),
                 sz_success_k);
    join_(backend.runtime, stream);
    sz_size_t const overflow = *workspace.overflow();

    subdocuments_workspace_t host_workspace(subdocuments_serial_.workspace, &engines.host, &pinned_tape);
    std::vector<sz_size_t> serial_offsets(count + 1, 0);
    expect_equal(subdocuments_serial_.search(&engines.host, &pinned_tape, nullptr, 0, serial_offsets.data(),
                                             &host_workspace.malformed_index, &host_workspace.overflow,
                                             host_workspace.data(), host_workspace.bytes, nullptr),
                 sz_success_k);
    std::size_t const total = serial_offsets[count];
    std::vector<sz_match_t> serial_matches(total);
    expect_equal(
        subdocuments_serial_.search(&engines.host, &pinned_tape, serial_matches.data(), total, serial_offsets.data(),
                                    &host_workspace.malformed_index, &host_workspace.overflow, host_workspace.data(),
                                    host_workspace.bytes, nullptr),
        sz_success_k);
    sz_size_t const found = serial_offsets[shallow + 1] - serial_offsets[shallow];
    expect_equal(counts[shallow], found);

    pinned_vector<sz_size_t> offsets = filled_vector(count + 1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
    pinned_vector<sz_match_t> matches = filled_vector(total, sz_match_t {},
                                                      pinned_allocator_<sz_match_t>(backend.runtime));
    sz_strings_view_t const stale_tape = stale_corpus.device;
    expect_equal(
        backend.subdocuments_search(&engines.device, &stale_tape, nullptr, 0, offsets.data(), workspace.malformed(),
                                    workspace.overflow(), workspace.block.get(), workspace.bytes, stream),
        sz_success_k);
    expect_equal(backend.subdocuments_search(&engines.device, &device_tape, matches.data(), total, offsets.data(),
                                             workspace.malformed(), workspace.overflow(), workspace.block.get(),
                                             workspace.bytes, stream),
                 sz_success_k);
    join_(backend.runtime, stream);
    expect_equal(*workspace.overflow(), overflow);
    sz_size_t before = 0;
    for (std::size_t index = 0; index != shallow; ++index) before += counts[index];
    expect_equal(offsets[shallow], before);
    expect_equal(offsets[shallow + 1] - offsets[shallow], found);
    for (sz_size_t index = 0; index != found; ++index) {
        sz_match_t const &match = matches[offsets[shallow] + index],
                         &serial = serial_matches[serial_offsets[shallow] + index];
        expect_true(match.haystack_index == serial.haystack_index && match.needle_index == serial.needle_index &&
                    match.byte_offset == serial.byte_offset && match.byte_length == serial.byte_length);
    }
    if (backend.subdocuments_contains) {
        pinned_vector<sz_u1x8_t> contained = filled_vector(sz_size_divide_round_up(count, 8), 0,
                                                           pinned_allocator_<sz_u1x8_t>(backend.runtime));
        expect_equal(
            backend.subdocuments_contains(&engines.device, &device_tape, contained.data(), workspace.malformed(),
                                          workspace.overflow(), workspace.block.get(), workspace.bytes, stream),
            sz_success_k);
        join_(backend.runtime, stream);
        expect_equal(*workspace.overflow(), overflow);
        expect_equal((contained[shallow >> 3] >> (shallow & 7)) & 1u, found != 0);
    }
    return overflow;
}

/** One random JSON value nesting at most @p depth levels, over few keys, so paths select often. */
inline std::string subdocuments_device_value_(split_mix_generator_t &generator, std::size_t depth) {
    static char const *const keys[] = {"a", "b", "c", "name", "x y", "\xC3\xA9", "a\\u0062", "\\\"q"};
    static char const *const scalars[] = {"1", "-2.5e3", "0", "true", "false", "null", "\"s\"", "\"q\\\"u\"", "\"\""};
    static char const *const blanks[] = {"", " ", "\n", "\t "}; // " " is one literal
    std::size_t const kind = depth ? generator() % 4 : 3;
    std::string text;
    if (kind == 3) return scalars[generator() % (sizeof(scalars) / sizeof(scalars[0]))];
    text += kind == 1 ? '[' : '{';
    for (std::size_t index = 0, members = generator() % 5; index != members; ++index) {
        if (index) text += ',';
        text += blanks[generator() % 4];
        if (kind != 1) text += "\"" + std::string(keys[generator() % (sizeof(keys) / sizeof(keys[0]))]) + "\":";
        text += subdocuments_device_value_(generator, depth - 1);
    }
    text += kind == 1 ? ']' : '}';
    return text;
}

/** Known corners: names, wildcards, descendants, indices and slices, escaped keys, slices an
 *  array's length settles, filters, XML paths, documents needing more frames than a thread's first
 *  stack holds, and malformed documents, which fail both tiers at the same index. */
inline void check_subdocuments_device_unit_(auto const &backend) {
    std::string const store =
        R"({"store": {"book": [{"author": "R", "price": 9}, {"author": "W"}, {"author": "M", "isbn": 0}], "bike": 1}})";
    check_subdocuments_against_serial_(backend, {store, "[]", "{}", "7", "{\"author\": [1, {\"author\": 2}]}"},
                                       {"$.store.book[*].author", "$..author", "$.store.*", "$..book[2]",
                                        "$..book[0:2]", "$..*", "$['store']['bike', 'book']"});
    check_subdocuments_against_serial_(backend, {"{\"a\\u0062\": 1, \"ab\": 2, \"\\u00e9\": [3]}"},
                                       {"$.ab", "$['\\u00e9'][0]"});

    // 45 documents run past one ballot and end mid-byte, so the bitmap's tail bits count too.
    std::vector<std::string> batch(45, "{\"b\": 2}");
    for (std::size_t index = 0; index < batch.size(); index += 3) batch[index] = "{\"a\": [1]}";
    check_subdocuments_against_serial_(backend, batch, {"$.a[0]"});

    // Negative indices and backward slices keep their array's nodes pending until it closes.
    check_subdocuments_against_serial_(
        backend, {store, "[1, [2, 3], [4, [5, 6, 7]]]", "[]"},
        {"$..book[-1]", "$..book[::-1].author", "$..[-2]", "$..book[-2:]", "$[-1:0:-1]"});

    // Filters decide at the close of the node they filter,
    // `search()` walking the regex engine's DFA there.
    check_subdocuments_against_serial_(
        backend, {store, R"([{"a": 1}, {"a": "q"}, "e", 3])"},
        {"$.store.book[?@.price < 10].author", "$..book[?@.isbn]", "$..[?@.author == 'W']", "$..[?length(@) > 1]",
         "$..[?count(@.*) == 2]", "$..[?value(@.a) == 1]", "$..[?search(@, 'e')]", "$..[?@.price && !@.isbn]"});

    // XML: names, wildcards, attributes, text around CDATA, sibling positions, namespaced names.
    std::string const library = std::string(R"(<?xml version="1.0"?><!-- c --><library xmlns:x="urn:x" id="L1">)") +
                                R"(<book id="b1"><title>R</title></book><book id="b2"><title>W<![CDATA[a<u>]]>e)" +
                                R"(</title><x:note x:kind="k">n</x:note></book><shelf><book id="b3"/></shelf>)" +
                                "tail</library>";
    check_subdocuments_against_serial_(backend, {library, "<a/>"},
                                       {"/library/book/title", "//book", "/library/book[2]/title/text()", "//@id",
                                        "/library/*/@*", "/library/text()", "//x:note/@x:kind", "//book[1]"},
                                       sz_subdocuments_xml_k);

    // Forty levels, past the first stacks, so the deep documents walk again with deeper ones:
    // plain, under a pending run and a filter at every depth, and as XML elements.
    std::string const deep = std::string(40, '[') + "1" + std::string(40, ']');
    check_subdocuments_against_serial_(backend, {deep, "[[1]]", deep + ' '}, {"$..*", "$..[0]"});
    check_subdocuments_against_serial_(backend, {deep, "[[1]]", deep}, {"$..[-1]", "$..[?@ == 1]", "$..[?@[?@ == 1]]"});
    // The smallest workspace seats three first stacks of 16 frames, past which both deep documents
    // under a filter, a frame per structural byte, overflow by exactly their count.
    // A call matching where the deep ones sit leaves counts, which a later overflow must not read.
    expect_equal(subdocuments_device_overflow_(backend, {deep, deep, "[[1]]"}, {"[1,1,1,1,1]", "[1,1,1,1,1]", "[[1]]"},
                                               {"$..[?@ == 1]"}, 2),
                 2);
    // Eight documents just past the frames a stack seats, each rounding up a chunk, which the
    // fastest workspace must all admit to the cooperative walk, or the one left out overflows.
    std::string const past_stack = std::string(32770, '[') + "1" + std::string(32770, ']');
    check_subdocuments_against_serial_(backend, std::vector<std::string>(8, past_stack), {"$..[-1]"});
    // Short documents past their share of the batch, each rounding up a chunk, which the fastest
    // workspace must also hold, or the last document, deeper than any stack seats, overflows.
    std::vector<std::string> past_share(23, std::string(256, ' ') + "1");
    past_share.push_back(std::string(65536, '[') + "1" + std::string(65536, ']'));
    check_subdocuments_against_serial_(backend, past_share, {"$[-1]"});
    std::string deep_markup;
    for (std::size_t level = 0; level != 40; ++level) deep_markup += "<a id=\"" + std::to_string(level) + "\">t";
    for (std::size_t level = 0; level != 40; ++level) deep_markup += "</a>";
    check_subdocuments_against_serial_(backend, {deep_markup, "<a><a/></a>"}, {"//a", "//a/text()", "//a[1]/@id"},
                                       sz_subdocuments_xml_k);

    // A warp walks keys, colons, values and escapes a lane each: every one lands on every lane of
    // its batch and on both sides of a window's edge, keys leave their live sets to the next batch,
    // and escaped keys, element positions and nesting past the stacks carry across batches.
    std::vector<std::string> shifted;
    std::vector<std::string> const pointers = {"$.type", "$.actor.login", "$.repo.name", "$[33].type"};
    for (std::size_t filler = 990; filler != 1060; ++filler)
        shifted.push_back("{\"pad\": \"" + std::string(filler, 'f') + "\\\\\\\"\", \"type\": \"x\", \"actor\": " +
                          "{\"login\": \"y\", \"id\": [1, {\"a\": 2}], \"n\": 12345678}, \"repo\": {\"name\": \"z\"}}");
    for (std::size_t length = 1020; length != 1030; ++length)
        shifted.push_back("{\"type\":\"" + std::string(length - 11, 'f') + "\"}");
    for (std::size_t members = 0; members != 40; ++members) {
        std::string text = "{";
        for (std::size_t index = 0; index != members; ++index) text += "\"k\": [1], \"n\": 2, ";
        shifted.push_back(text + "\"type\": [3], \"actor\": {\"login\": 4}, \"ty\\u0070e\": 5}");
    }
    std::string array = "[", nest, closers;
    for (std::size_t index = 0; index != 80; ++index)
        array += (index ? ", " : "") +
                 (index % 3 ? std::to_string(index) : "{\"type\": [" + std::to_string(index) + "]}");
    shifted.push_back(array + "]");
    for (std::size_t level = 0; level != 40; ++level) nest += "{\"actor\": [", closers += "]}";
    shifted.push_back(nest + "{\"login\": 1}" + closers);
    check_subdocuments_against_serial_(backend, shifted, pointers);
    check_subdocuments_against_serial_(backend, shifted, {"$..login", "$..[1]", "$..type[0]"});
    // Malformed in a walked container, after the root, or inside a skipped one, which only its
    // brackets are counted in, so both tiers accept it.
    for (std::string const malformed :
         {"{\"actor\": {\"login\" 1}}", "{\"type\": \"x\"} 2", "{\"type\": \"x\"}}", "{\"type\": \"x\"]",
          "{\"type\": \"x\" \"actor\": 1}", "{\"type\": \"x\",}", "{\"type\"}", "{\"type\": tru}", "{\"type\": \"x",
          "{\"actor\": {\"login\": 1}", "{\"actor\": {\"login\": 1]}", "{, \"type\": 1}", "{\"type\": 1,, \"a\": 2}",
          "{\"type\"::1}", "{\"ty\\qe\": 1}", "{\"a\": [1 2], \"type\": 1}", "{\"a\": {\"b\": [}], \"type\": 1}",
          "{\"a\": {\"\\q\": 1}, \"type\": 1}"})
        for (std::size_t filler : {0, 1000, 1010, 1017, 1023})
            check_subdocuments_against_serial_(
                backend,
                {"{}", filler ? "{\"pad\": \"" + std::string(filler, 'f') + "\", " + malformed.substr(1) : malformed},
                pointers);
    // A `/` outside strings fails a document even inside a skipped container, on either side of a
    // window's edge and in a document long enough for the device to walk in chunks, while slashes
    // in strings pass.
    for (std::size_t filler : {0, 1000, 1017, 1023, 2050, 140000})
        for (char const *between : {", /**/ ", ", // ]\n", ", \"/*\", "})
            check_subdocuments_against_serial_(
                backend, {"{}", "{\"a\": [\"" + std::string(filler, 'f') + "\"" + between + "1], \"type\": 1}"},
                pointers);

    // Unbalanced, unterminated and stray bytes, each after a well-formed document.
    check_subdocuments_against_serial_(backend, {"{}", "{\"a\": [1, 2}"}, {"$..*"});
    check_subdocuments_against_serial_(backend, {"[1]", "[1]", "{\"a\": \"open"}, {"$.a"});
    check_subdocuments_against_serial_(backend, {"[1] x"}, {"$[0]"});
    check_subdocuments_against_serial_(backend, {"<a/>", "<a><b></a>"}, {"//a"}, sz_subdocuments_xml_k);
    check_subdocuments_against_serial_(backend, {"<a/>", "<!DOCTYPE a [<!ENTITY e 'x'>]><a/>"}, {"//a"},
                                       sz_subdocuments_xml_k);

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
    // Both blocks, the nested regex's included, are device copies, and a captured count replays.
    {
        device_corpus_t corpus(backend.runtime, std::vector<std::string> {store, "[]", R"([{"a": "q"}, "e"])"});
        pinned_strings_t const vocabulary = staged_(backend.runtime, {"$..author", "$..[?search(@, 'e')]"});
        subdocuments_device_engines_t engines(vocabulary, backend, sz_subdocuments_json_k);
        expect_true(device_only_(engines.device.tables.device) && device_only_(engines.device.regex.tables.device));
        sz_strings_view_t const pinned_tape = corpus.pinned.view().raw, device_tape = corpus.device;
        subdocuments_device_workspace_t workspace(backend, engines.device, 3, strings_bytes_(&pinned_tape));
        sz_stream_t const stream = backend.runtime.stream;
        pinned_vector<sz_size_t> counts = filled_vector(3, 0, pinned_allocator_<sz_size_t>(backend.runtime)),
                                 replayed = filled_vector(3, 7, pinned_allocator_<sz_size_t>(backend.runtime));
        auto const count = [&](sz_size_t *output, sz_stream_t queue) {
            return backend.subdocuments_counts(&engines.device, &device_tape, output, sizeof(sz_size_t),
                                               workspace.malformed(), workspace.overflow(), workspace.block.get(),
                                               workspace.bytes, queue);
        };
        expect_equal(count(counts.data(), stream), sz_success_k);
        join_(backend.runtime, stream);
        expect_equal(*workspace.overflow(), 0);
        *workspace.overflow() = STRINGZILLA_SIZE_MAX;
        check_graph_replay_(backend.runtime, [&](sz_stream_t adopted) { return count(replayed.data(), adopted); });
        expect_equal(*workspace.overflow(), 0);
        expect_true(std::equal(replayed.begin(), replayed.end(), counts.begin()));
    }
#endif
}

/** A JSON document of tens of megabytes, which the device walks over chunks: a wide array of
 *  scalars, a wide array of objects with escaped keys and strings, a chain 100'000 levels deep, and
 *  strings whose runs of backslashes cross chunks. */
inline std::string subdocuments_device_large_(split_mix_generator_t &generator) {
    std::string text = "{\"wide\": [", closers;
    for (std::size_t index = 0; index != 3000000; ++index) text += (index ? "," : "") + std::to_string(index % 997);
    text += "], \"objects\": [";
    for (std::size_t index = 0; index != 150000; ++index)
        text += (index ? ", {\"a\": " : "{\"a\": ") + std::to_string(index) + ", \"b\": [" + std::to_string(index % 7) +
                ", \"q\\\"\\\\\"], \"name\": \"n" + std::to_string(index % 13) + "\", \"a\\u0062\": true}";
    text += "], \"deep\": ";
    for (std::size_t level = 0; level != 100000; ++level) {
        text += level % 3 ? "[" : "{\"x\": ";
        closers += level % 3 ? ']' : '}';
    }
    text += "{\"a\": 1, \"x\": [1, 2, 3]}";
    text.append(closers.rbegin(), closers.rend());
    text += ", \"strings\": [";
    for (std::size_t index = 0; index != 200; ++index)
        text += (index ? ", \"" : "\"") + std::string(2 * (generator() % 400), '\\') + "\\\"e\"";
    return text + "]}";
}

/** One unbalanced batch: a document of tens of megabytes between two of a few megabytes, amid
 *  thousands of empty, scalar and few-byte ones, under names, wildcards, descendants, positive and
 *  negative indices, backward slices and unions; then the same batch with a comma missing inside an
 *  array the paths enter, which fails at the middle document's index while the large documents
 *  around it still walk in one pipeline. */
inline void check_subdocuments_device_unbalanced_(split_mix_generator_t &generator, auto const &backend) {
    static char const *const tiny[] = {"{}", "[]", "7", "\"s\"", "null", "true", "[1]", "{\"a\": 1}", "-0.5e3"};
    std::vector<std::string> const paths = {"$.wide[-1]",     "$.wide[::-1000000]",
                                            "$.objects[*].a", "$..a",
                                            "$..b[-1]",       "$.objects[5:1:-2]['a', 'name']",
                                            "$..x[-1]",       "$['wide', 'strings'][0]",
                                            "$..ab",          "$.objects[-1:-4:-1].b[-2]",
                                            "$.deep..a",      "$.*"};
    std::string const large = subdocuments_device_large_(generator);
    std::string wide = "{\"wide\": [", objects = "[";
    for (std::size_t index = 0; index != 400000; ++index) wide += (index ? "," : "") + std::to_string(index % 991);
    for (std::size_t index = 0; index != 60000; ++index)
        objects += (index ? ", {\"a\": " : "{\"a\": ") + std::to_string(index) + ", \"x\": [" +
                   std::to_string(index % 5) + "]}";
    wide += "], \"a\": 1}", objects += "]";
    std::vector<std::string> documents;
    std::size_t middle = 0;
    for (std::size_t index = 0; index != 4000; ++index) {
        if (index == 1000) documents.push_back(wide);
        if (index == 2000) middle = documents.size(), documents.push_back(large);
        if (index == 3000) documents.push_back(objects);
        documents.push_back(index % 3 ? std::string(tiny[index % 9]) : subdocuments_device_value_(generator, 2));
    }
    check_subdocuments_against_serial_(backend, documents, paths);
    documents[middle][large.find(',')] = ' ';
    check_subdocuments_against_serial_(backend, documents, paths);
}

/** Random documents of every size, under random vocabularies of JSON paths, slices and filters
 *  among them, and one unbalanced batch. */
inline void check_subdocuments_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    static char const *const pool[] = {"$.a",      "$.a.b",     "$..b",        "$.*",         "$[*]",     "$..[0]",
                                       "$.a[1:3]", "$..c[::2]", "$['a', 'b']", "$..*",        "$.name.*", "$..['x y']",
                                       "$[-1]",    "$..[::-2]", "$..[?@.a]",   "$..[?@ == 1]"};
    for (std::size_t round = 0; round != scaled_iterations(16); ++round) {
        std::vector<std::string> paths, documents;
        for (std::size_t index = 0; index != 1 + round % 4; ++index)
            paths.push_back(pool[generator() % (sizeof(pool) / sizeof(pool[0]))]);
        for (std::size_t index = 0; index != 1 + round % 64; ++index)
            documents.push_back(subdocuments_device_value_(generator, 1 + round % 6));
        for (std::size_t index = 0; index != round % 3; ++index) {
            std::string array = "[";
            for (std::size_t element = 0; element != 2000; ++element)
                array += (element ? "," : "") + subdocuments_device_value_(generator, 4);
            documents.push_back(array + "]");
        }
        end_off_word_(documents);
        check_subdocuments_against_serial_(backend, documents, paths);
    }
    check_subdocuments_device_unbalanced_(generator, backend);
}

/** What the device verbs refuse before any launch: outputs and verdict words a kernel cannot reach,
 *  a zero stride, and a null, misaligned or short workspace. */
inline void check_subdocuments_device_safety_(auto const &backend) {
    sz_stream_t const stream = backend.runtime.stream;
    device_corpus_t corpus(backend.runtime, {"{\"a\": 1}"});
    pinned_strings_t const vocabulary = staged_(backend.runtime, {"$.a"});
    subdocuments_device_engines_t engines(vocabulary, backend, sz_subdocuments_json_k);
    sz_strings_view_t const device_tape = corpus.device;
    subdocuments_device_workspace_t workspace(backend, engines.device, 1, 0);
    void *const block = workspace.block.get();
    sz_size_t host_words[2] = {STRINGZILLA_SIZE_MAX, STRINGZILLA_SIZE_MAX};
    std::vector<sz_size_t> host_counts(1, 0);
    expect_equal(
        backend.subdocuments_counts(&engines.device, &device_tape, host_counts.data(), sizeof(sz_size_t),
                                    workspace.malformed(), workspace.overflow(), block, workspace.bytes, stream),
        sz_device_memory_mismatch_k);
    pinned_vector<sz_size_t> counts = filled_vector(1, STRINGZILLA_SIZE_MAX,
                                                    pinned_allocator_<sz_size_t>(backend.runtime));
    expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t),
                                             &host_words[0], &host_words[1], block, workspace.bytes, stream),
                 sz_device_memory_mismatch_k);
    subdocuments_device_workspace_t const padded(backend, engines.device, 1, 4096);
    expect_true(padded.bytes >= workspace.bytes + sizeof(sz_size_t));

    // A count, or a filtered walk's frame per byte, past any memory is refused instead of wrapping.
    pinned_strings_t const filtered_vocabulary = staged_(backend.runtime, {"$[?@.a]"});
    subdocuments_device_engines_t filtered(filtered_vocabulary, backend, sz_subdocuments_json_k);
    sz_workspace_t beyond {};
    for (auto const &[engine, count, bytes] :
         {std::tuple<sz_subdocuments_engine_t const *, sz_size_t, sz_size_t> {&engines.device,
                                                                              STRINGZILLA_SIZE_MAX / 8 - 1, 1000000},
          std::tuple<sz_subdocuments_engine_t const *, sz_size_t, sz_size_t> {&engines.device, STRINGZILLA_SIZE_MAX, 0},
          std::tuple<sz_subdocuments_engine_t const *, sz_size_t, sz_size_t> {&filtered.device, 1,
                                                                              STRINGZILLA_SIZE_MAX / 2}})
        expect_equal(backend.subdocuments_workspace(engine, count, bytes, &beyond, stream), sz_unexpected_dimensions_k);
    for (auto const &[pointer, bytes, refusal] :
         {std::tuple<void *, sz_size_t, sz_status_t> {block, workspace.bytes - 1, sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_status_t> {nullptr, 0, sz_unexpected_dimensions_k},
          std::tuple<void *, sz_size_t, sz_status_t> {padded.block.get() + sizeof(sz_size_t), workspace.bytes,
                                                      sz_misaligned_k}})
        expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t),
                                                 workspace.malformed(), workspace.overflow(), pointer, bytes, stream),
                     refusal);
    expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, counts.data(), sizeof(sz_size_t), nullptr,
                                             workspace.overflow(), block, workspace.bytes, stream),
                 sz_unexpected_dimensions_k);
    if (backend.subdocuments_contains) {
        std::vector<sz_u1x8_t> host_contained(1, 0);
        sz_strings_view_t const empty {};
        expect_equal(
            backend.subdocuments_contains(&engines.device, &device_tape, host_contained.data(), workspace.malformed(),
                                          workspace.overflow(), block, workspace.bytes, stream),
            sz_device_memory_mismatch_k);
        expect_equal(backend.subdocuments_contains(&engines.device, &empty, nullptr, workspace.malformed(),
                                                   workspace.overflow(), block, workspace.bytes, stream),
                     sz_success_k);
        join_(backend.runtime, stream);
        expect_true(*workspace.malformed() == 0 && *workspace.overflow() == 0);
    }
    expect_equal(backend.subdocuments_counts(&engines.device, &device_tape, counts.data(), 0, workspace.malformed(),
                                             workspace.overflow(), block, workspace.bytes, stream),
                 sz_unexpected_dimensions_k);
    expect_equal(counts[0], STRINGZILLA_SIZE_MAX);
    workspace.block.reset();
    engines.reset();
    expect_equal(engines.heap.live_allocations, 0);
}

#pragma endregion Subdocuments Checks

#pragma region UTF8 Uncased Checks

/** @p fold called the way a CPU fold is, its text, output and length staged where the device
 *  reaches them and the stream joined, so the CPU fold checks drive it unchanged. */
inline auto utf8_uncased_fold_staged_(auto const &backend) {
    return [&backend](sz_cptr_t source, sz_size_t length, sz_ptr_t target, sz_size_t *target_length,
                      sz_stream_t) -> sz_status_t {
        pinned_vector<char> staged_source = copied_vector({source, source + length},
                                                          pinned_allocator_<char>(backend.runtime)),
                            staged_target = filled_vector(length * 3 + 4, char(0x5A),
                                                          pinned_allocator_<char>(backend.runtime));
        pinned_vector<sz_size_t> staged_length = filled_vector(1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
        sz_status_t const status = backend.utf8_uncased_fold(staged_source.data(), length, staged_target.data(),
                                                             staged_length.data(), backend.runtime.stream);
        if (status != sz_success_k) return status;
        join_(backend.runtime, backend.runtime.stream);
        expect_true(staged_length[0] <= length * 3);
        expect_true(std::all_of(staged_target.begin() + length * 3, staged_target.end(),
                                [](char byte) { return byte == char(0x5A); }));
        std::copy(staged_target.begin(), staged_target.begin() + staged_length[0], target);
        *target_length = staged_length[0];
        return status;
    };
}

/** The device fold against the serial one, over the battery every CPU fold is held to. */
inline void check_utf8_uncased_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    check_uncased_fold_equivalence_(generator, sz_utf8_uncased_fold_serial, utf8_uncased_fold_staged_(backend), 4000,
                                    scaled_iterations(1200));
}

/** The malformed inputs every CPU fold survives, which the device folds byte for byte as serial
 *  does, and memory the device cannot reach, which it refuses rather than reading. */
inline void check_utf8_uncased_device_safety_(split_mix_generator_t &generator, auto const &backend) {
    auto const staged = utf8_uncased_fold_staged_(backend);
    std::vector<char> expected, produced;
    auto const compare = [&](char const *input, std::size_t length) {
        expected.resize(length * 3 + 4), produced.resize(length * 3 + 4);
        sz_size_t const expected_length = kernel_result<sz_size_t>(sz_utf8_uncased_fold_serial, input, length,
                                                                   expected.data());
        sz_size_t const produced_length = kernel_result<sz_size_t>(staged, input, length, produced.data());
        if (produced_length != expected_length ||
            !std::equal(expected.begin(), expected.begin() + expected_length, produced.begin()))
            fail_backend_(backend.name, "a text folds differently from serial");
    };
    for_each_adversarial_utf8_input_(generator, scaled_iterations(1000), compare);
    for (std::size_t length : {std::size_t(16383), std::size_t(16384), std::size_t(16385)}) {
        std::string input(length, 'A');
        input.replace(length - 2, 2, "\xC3\x9F", 2);
        compare(input.data(), input.size());
    }
    std::string malformed(65539, char(0x80));
    malformed += "\xC3\x9F\xF0\x9F";
    compare(malformed.data(), malformed.size());

    std::string const host_source = "HELLO";
    pinned_vector<char> source = copied_vector({host_source.begin(), host_source.end()},
                                               pinned_allocator_<char>(backend.runtime)),
                        target = filled_vector(host_source.size() * 3, {}, pinned_allocator_<char>(backend.runtime));
    pinned_vector<sz_size_t> target_length = filled_vector(1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<char> host_target(host_source.size() * 3);
    sz_size_t host_length = 0;
    if (backend.utf8_uncased_fold(host_source.data(), host_source.size(), target.data(), target_length.data(),
                                  backend.runtime.stream) != sz_device_memory_mismatch_k ||
        backend.utf8_uncased_fold(source.data(), source.size(), host_target.data(), target_length.data(),
                                  backend.runtime.stream) != sz_device_memory_mismatch_k ||
        backend.utf8_uncased_fold(source.data(), source.size(), target.data(), &host_length, backend.runtime.stream) !=
            sz_device_memory_mismatch_k)
        fail_backend_(backend.name, "a fold of memory the device cannot reach was not refused");
}

#pragma endregion UTF8 Uncased Checks

#pragma region UTF8 Normalization Checks

/** The normalizer of @p backend called the way a CPU one is, its text, output and length staged
 *  where the device reaches them and the stream joined, so the CPU checks drive it unchanged. */
inline auto utf8_normalize_staged_(auto const &backend) {
    return [&backend](sz_cptr_t source, sz_size_t length, sz_normal_form_t form, sz_ptr_t target,
                      sz_size_t *target_length, sz_stream_t) -> sz_status_t {
        pinned_vector<char> staged_source = copied_vector({source, source + length},
                                                          pinned_allocator_<char>(backend.runtime)),
                            staged_target = filled_vector(sz_utf8_normalize_target_capacity(length, form) + 4,
                                                          char(0x5A), pinned_allocator_<char>(backend.runtime));
        pinned_vector<sz_size_t> staged_length = filled_vector(1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
        sz_status_t status = backend.utf8_normalize(staged_source.data(), length, form, staged_target.data(),
                                                    staged_length.data(), backend.runtime.stream);
        if (status == sz_success_k)
            status = sz_stream_synchronize_best(backend.runtime.capabilities, backend.runtime.stream);
        // A failed call leaves no length to trust.
        if (status != sz_success_k) return status;
        if (!expect_true(staged_length[0] <= sz_utf8_normalize_target_capacity(length, form)))
            return sz_status_unknown_k;
        expect_true(
            std::all_of(staged_target.end() - 4, staged_target.end(), [](char byte) { return byte == char(0x5A); }));
        std::copy(staged_target.begin(), staged_target.begin() + staged_length[0], target);
        *target_length = staged_length[0];
        return status;
    };
}

/** The device normalizer against the serial one over the shared Unicode corpus. */
inline void check_utf8_normalize_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    check_utf8_normalized_text_equivalence_(generator, utf8_normalize_staged_(backend));
}

/** Adversarial inputs and bulk boundaries against serial, plus inaccessible-memory refusals. */
inline void check_utf8_normalize_device_safety_(split_mix_generator_t &generator, auto const &backend) {
    auto const staged = utf8_normalize_staged_(backend);
    std::vector<char> expected, produced;
    auto const compare = [&](char const *input, std::size_t length) {
        std::size_t const capacity = sz_utf8_normalize_target_capacity(length, sz_normal_form_nfkd_k);
        expected.resize(capacity), produced.resize(capacity);
        for (sz_normal_form_t form : normal_forms_) {
            sz_size_t expected_length = 0;
            expect_equal(sz_utf8_normalize_best(input, length, form, expected.data(), &expected_length, sz_cap_serial_k,
                                                nullptr),
                         sz_success_k);
            sz_size_t const produced_length = kernel_result<sz_size_t>(staged, input, length, form, produced.data());
            if (produced_length != expected_length ||
                !std::equal(expected.begin(), expected.begin() + expected_length, produced.begin()))
                fail_backend_(backend.name, "a text normalizes differently from serial");
        }
    };
    for_each_adversarial_utf8_input_(generator, scaled_iterations(1000), [&](char const *input, std::size_t length) {
        if (sz_utf8_find_malformed(input, length) == STRINGZILLA_NULL_CHAR) compare(input, length);
    });
    std::string hangul(17 * 1024 - 3, 'x');
    hangul += "\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8";
    hangul.append(1024, 'y');
    compare(hangul.data(), hangul.size());
    // Every form keeps 64 marks, which no kernel may split, and the stray byte after them at 16512.
    std::string stray(16384, '.');
    stray += repeat("\xCC\x96", 64) + '\x80';
    for (sz_normal_form_t const form : normal_forms_) {
        std::string output(sz_utf8_normalize_target_capacity(stray.size(), form), '\0');
        output.resize(kernel_result<sz_size_t>(staged, stray.data(), stray.size(), form, output.data()));
        if (output != stray) fail_backend_(backend.name, "a stray byte after a long run of marks is lost");
    }
    check_utf8_normalize_long_runs_(staged);
    check_utf8_normalize_vietnamese_(staged);
    std::string malformed(65539, char(0x80));
    malformed += "e\xCC\x81\xF0\x9F";
    compare(malformed.data(), malformed.size());

    std::string const host_source = "caf\xC3\xA9";
    pinned_vector<char> source = copied_vector({host_source.begin(), host_source.end()},
                                               pinned_allocator_<char>(backend.runtime)),
                        target = filled_vector(
                            sz_utf8_normalize_target_capacity(host_source.size(), sz_normal_form_nfd_k), {},
                            pinned_allocator_<char>(backend.runtime));
    pinned_vector<sz_size_t> target_length = filled_vector(1, 0, pinned_allocator_<sz_size_t>(backend.runtime));
    std::vector<char> host_target(sz_utf8_normalize_target_capacity(host_source.size(), sz_normal_form_nfd_k));
    sz_size_t host_length = 0;
    if (backend.utf8_normalize(host_source.data(), host_source.size(), sz_normal_form_nfd_k, target.data(),
                               target_length.data(), backend.runtime.stream) != sz_device_memory_mismatch_k ||
        backend.utf8_normalize(source.data(), source.size(), sz_normal_form_nfd_k, host_target.data(),
                               target_length.data(), backend.runtime.stream) != sz_device_memory_mismatch_k ||
        backend.utf8_normalize(source.data(), source.size(), sz_normal_form_nfd_k, target.data(), &host_length,
                               backend.runtime.stream) != sz_device_memory_mismatch_k)
        fail_backend_(backend.name, "a normalization of memory the device cannot reach was not refused");
    for (sz_normal_form_t form : normal_forms_)
        if (backend.utf8_normalize(source.data(), STRINGZILLA_SIZE_MAX, form, target.data(), target_length.data(),
                                   backend.runtime.stream) != sz_unexpected_dimensions_k)
            fail_backend_(backend.name, "an overflowing normalization length was not refused");
}

#pragma endregion UTF8 Normalization Checks

#pragma region Strings Checks

/** The same strings where a device reaches them, in both layouts a device verb reads: a tape of
 *  32-bit offsets the device gathers from a pinned one, and a hand-built pinned tape of 64-bit
 *  ones, which the device reads over the bus, as the library gathers no wide offsets. */
class strings_device_tapes_t {

    /** The 32-bit tape, gathered on the host into pinned blocks. */
    pinned_strings_t narrow_pinned_;

    /** The 32-bit tape, gathered by the device from @c narrow_pinned_ into the backend's arena. */
    sz_strings_view_t narrow_device_ {};

    /** The bytes of every string of the 64-bit tape, back to back. */
    pinned_vector<char> wide_payload_;

    /** Offsets into @c wide_payload_, one per string and one past the end of the last string. */
    pinned_vector<sz_u64_t> wide_offsets_;

  public:
    strings_device_tapes_t(device_backend_t const &runtime, std::vector<std::string> const &strings)
        : narrow_pinned_(staged_(runtime, strings)), narrow_device_(uploaded_(runtime, narrow_pinned_.view().raw)),
          wide_payload_(pinned_allocator_<char>(runtime)),
          wide_offsets_(filled_vector(1, 0, pinned_allocator_<sz_u64_t>(runtime))) {
        for (std::string const &string : strings) {
            expect_equal(wide_payload_.append({string.data(), string.size()}), status_t::success_k);
            expect_equal(wide_offsets_.push_back(wide_payload_.size()), status_t::success_k);
        }
    }

    /** Both layouts, by name. */
    std::array<named_strings_t, 2> all() const noexcept {
        strings_view_t const wide(wide_payload_.data(), wide_offsets_.data(), wide_offsets_.size() - 1);
        return {{{"a 32-bit tape", narrow_device_}, {"a 64-bit tape", wide.raw}}};
    }
};

/** Writes @p strings into pinned rows of widths around a vector's from both device layouts, in
 *  order and through @p order, demanding serial's bytes, stride gaps and longest length. */
inline void check_strings_device_rows_(device_backend_t const &runtime, strings_backend_t const &kernels,
                                       std::vector<std::string> const &strings, pinned_vector<sz_size_t> const &order) {
    strings_layouts_t const host(strings);
    sz_strings_view_t const host_view = host.u32_tape();
    strings_device_tapes_t const tapes(runtime, strings);
    sz_size_t const *const selections[] = {nullptr, order.data()};
    for (named_strings_t const &layout : tapes.all())
        for (sz_size_t const *selection : selections)
            for (sz_size_t const width : {0, 1, 7, 33, 64}) {
                sz_size_t const count = selection ? order.size() : strings.size(), stride = width + 3;
                std::vector<char> expected(count * stride, '#');
                pinned_vector<char> written = filled_vector(count * stride, '#', pinned_allocator_<char>(runtime));
                pinned_vector<sz_size_t> written_longest = filled_vector(1, 0, pinned_allocator_<sz_size_t>(runtime));
                sz_strings_rows_t const expected_rows {expected.data(), stride, width};
                sz_strings_rows_t const written_rows {written.data(), stride, width};
                sz_size_t expected_longest = 0;
                expect_equal(
                    sz_strings_to_rows_serial(&host_view, selection, count, &expected_rows, &expected_longest, nullptr),
                    sz_success_k);
                expect_equal(kernels.to_rows(&layout.view, selection, count, &written_rows, written_longest.data(),
                                             runtime.stream),
                             sz_success_k);
                join_(runtime, runtime.stream);
                if (!std::equal(expected.begin(), expected.end(), written.begin()) ||
                    written_longest[0] != expected_longest)
                    fail_backend_(kernels.name, fmt::format("rows {} wide from {} {} differ from serial", width,
                                                            layout.name, selection ? "reordered" : "in order")
                                                    .c_str());
            }
}

/** The caller's blocks a device strings verb writes into: a pinned tape of @c count strings over
 *  @c payload_bytes, filled so unwritten bytes show, the pinned words whose second unescape writes
 *  the malformed index into, and device scratch of the size the query of @c verb names. */
struct strings_device_output_t {
    pinned_vector<char> payload;
    pinned_vector<sz_u32_t> offsets;
    pinned_vector<sz_size_t> reports;
    sz_size_t scratch_bytes = 0;
    std::unique_ptr<char, device_block_release_t> scratch;

    strings_device_output_t(device_backend_t const &runtime, strings_verb_t verb, sz_size_t count,
                            sz_size_t payload_bytes)
        : payload(filled_vector(payload_bytes, '#', pinned_allocator_<char>(runtime))),
          offsets(filled_vector(count + 1, 0xFFFFFFFFu, pinned_allocator_<sz_u32_t>(runtime))),
          reports(filled_vector(2, STRINGZILLA_SIZE_MAX, pinned_allocator_<sz_size_t>(runtime))) {
        device_policy_allocator<char> const allocator(runtime.device, runtime.stream);
        sz_capability_t const capabilities = runtime.capabilities;
        sz_workspace_t needed {};
        sz_size_t capacity = 0;
        sz_status_t status = sz_success_k;
        switch (verb.kernel) {
        case sz_kernel_strings_escape_k:
            status = sz_strings_escape_workspace_best(count, 0, verb.kind, &capacity, &needed, capabilities,
                                                      runtime.stream);
            break;
        case sz_kernel_strings_unescape_k:
            status = sz_strings_unescape_workspace_best(count, 0, &capacity, &needed, capabilities, runtime.stream);
            break;
        case sz_kernel_strings_normalize_k:
            status = sz_strings_normalize_workspace_best(count, 0, verb.form, &capacity, &needed, capabilities,
                                                         runtime.stream);
            break;
        case sz_kernel_strings_lookup_k:
            status = sz_strings_lookup_workspace_best(count, 0, &capacity, &needed, capabilities, runtime.stream);
            break;
        default: status = sz_strings_to_tape_workspace_best(count, 0, &capacity, &needed, capabilities, runtime.stream);
        }
        expect_equal(status, sz_success_k);
        expect_true(needed.host.fastest_bytes == 0 && needed.device.smallest_bytes == needed.device.fastest_bytes);
        scratch_bytes = needed.device.smallest_bytes;
        if (scratch_bytes) scratch = {allocator.allocate(scratch_bytes), {allocator, scratch_bytes}};
    }

    sz_strings_span_t span() noexcept {
        sz_strings_span_t tape {};
        tape.layout = sz_strings_u32_tape_k, tape.count = offsets.size() - 1, tape.payload_bytes = payload.size();
        tape.data.u32_tape.data = payload.data(), tape.data.u32_tape.offsets = offsets.data();
        return tape;
    }

    /** Calls @p verb of @p kernels on the device into this tape, joining its stream. */
    strings_outcome_t written(device_backend_t const &runtime, strings_backend_t const &kernels, strings_verb_t verb,
                              sz_strings_view_t const &strings, sz_size_t const *order, sz_size_t count) {
        return strings_outcome_(kernels, verb, strings, order, count, span(), reports.data(), scratch.get(),
                                scratch_bytes, &runtime);
    }
};

/** Serial's @p outcome as a device reports it: a malformed string named by its index alone. */
inline strings_outcome_t strings_device_expected_(strings_outcome_t outcome) {
    if (outcome.status == sz_invalid_utf8_k) outcome.status = sz_success_k;
    return outcome;
}

/** Runs one verb of @p kernels and of serial over @p strings, the device reading both its layouts,
 *  in order and through @p order, into pinned tapes of the most payload the verb may need, exactly
 *  what it needs, and half that, demanding serial's outcome at each, which holds every byte up to
 *  the last offset, and no byte written past it. */
inline void check_strings_device_verb_(device_backend_t const &runtime, strings_backend_t const &kernels,
                                       strings_verb_t verb, std::vector<std::string> const &strings,
                                       pinned_vector<sz_size_t> const &order) {
    strings_layouts_t const host(strings);
    sz_strings_view_t const host_view = host.u32_tape();
    strings_device_tapes_t const tapes(runtime, strings);
    strings_backend_t const serial = strings_serial_backend_();
    sz_size_t const *const selections[] = {nullptr, order.data()};
    for (sz_size_t const *selection : selections) {
        sz_size_t const count = selection ? order.size() : strings.size();
        std::vector<sz_size_t> const lengths = strings_lengths_(host_view, selection, count);
        sz_size_t const longest = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
        heap_vector<char> scratch = filled_vector(
            verb.kernel == sz_kernel_strings_normalize_k ? sz_utf8_normalize_target_capacity(longest, verb.form) : 0,
            {}, heap_allocator_<char>());
        strings_outcome_t const bounded = strings_bounded_(serial, verb, host_view, selection, count);
        sz_size_t needed = 0;
        for (std::string const &string : bounded.strings) needed += string.size();
        sz_size_t const bound = strings_bound_(verb, count,
                                               std::accumulate(lengths.begin(), lengths.end(), sz_size_t {0}));
        for (sz_size_t const capacity : {bound, needed, needed / 2}) {
            sz_size_t reports[2];
            tape_buffers_t reference_tape(count, capacity);
            strings_outcome_t const expected = strings_device_expected_(
                strings_outcome_(serial, verb, host_view, selection, count, reference_tape.span(), reports,
                                 scratch.data(), scratch.size()));
            for (named_strings_t const &layout : tapes.all()) {
                strings_device_output_t output(runtime, verb, count, capacity);
                strings_outcome_t const outcome = output.written(runtime, kernels, verb, layout.view, selection, count);
                auto const unwritten = output.payload.begin() + min_of<sz_size_t>(output.offsets[count], capacity);
                if (outcome == expected &&
                    std::all_of(unwritten, output.payload.end(), [](char byte) { return byte == '#'; }))
                    continue;
                fmt::println(stderr, "{} from {} {} into {} payload bytes: {} instead of {}", strings_verb_name_(verb),
                             layout.name, selection ? "reordered" : "in order", capacity, outcome, expected);
                fail_backend_(kernels.name, "a device strings kernel disagreed with serial");
            }
        }
    }
}

/** A string spanning many blocks gathered and looked up from both device layouts, in its own order,
 *  whose bytes spread across the grid, and through an order, matching serial at every capacity. */
inline void check_strings_device_long_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    std::string string((1 << 20) + 3, '\0');
    for (std::size_t index = 0; index != string.size(); ++index) string[index] = static_cast<char>(index * 131 + 7);
    pinned_vector<sz_size_t> const order = filled_vector(1, 0, pinned_allocator_<sz_size_t>(runtime));
    for (sz_kernel_kind_t const kernel : {sz_kernel_strings_to_tape_k, sz_kernel_strings_lookup_k})
        check_strings_device_verb_(runtime, kernels, {kernel}, {string}, order);
}

/** Every device verb refuses, before writing anything, output offsets starting inside the offsets
 *  it reads and offsets it reads starting inside the output's, over separate payloads, and Metal a
 *  gather into a payload starting inside the one it reads. */
inline void check_strings_device_overlaps_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    char const text[] = "facadedecade";
    pinned_vector<char> const payload = copied_vector({text, text + 12}, pinned_allocator_<char>(runtime));
    sz_u32_t const offsets[] = {0, 6, 6, 12};
    for (strings_verb_t const verb : strings_verbs_())
        for (std::size_t const input_shift : {0, 1}) {
            strings_device_output_t output(runtime, verb, 4, 64);
            std::copy(offsets, offsets + 4, output.offsets.begin() + input_shift);
            sz_strings_view_t const input = strings_view_t(payload.data(), output.offsets.data() + input_shift, 3).raw;
            sz_strings_span_t tape = output.span();
            tape.count = 3, tape.data.u32_tape.offsets = output.offsets.data() + 1 - input_shift;
            expect_equal(strings_outcome_(kernels, verb, input, nullptr, 3, tape, output.reports.data(),
                                          output.scratch.get(), output.scratch_bytes, &runtime)
                             .status,
                         sz_unexpected_dimensions_k);
        }
    if (runtime.capabilities & sz_cap_metal_k) {
        strings_verb_t const gather {sz_kernel_strings_to_tape_k};
        strings_device_output_t output(runtime, gather, 3, 13);
        pinned_vector<sz_u32_t> const input_offsets = copied_vector({offsets, 4}, pinned_allocator_<sz_u32_t>(runtime));
        std::memcpy(output.payload.data(), text, 12);
        sz_strings_view_t const input = strings_view_t(output.payload.data(), input_offsets.data(), 3).raw;
        sz_strings_span_t tape = output.span();
        ++tape.data.u32_tape.data, --tape.payload_bytes;
        expect_equal(strings_outcome_(kernels, gather, input, nullptr, 3, tape, output.reports.data(),
                                      output.scratch.get(), output.scratch_bytes, &runtime)
                         .status,
                     sz_unexpected_dimensions_k);
    }
}

/** Every device verb fills an empty tape from a zeroed view of no strings, and takes a tape of no
 *  payload bytes whatever its payload pointer, keeping no string and naming the bytes all need, an
 *  unescape only those before its first malformed string. */
inline void check_strings_device_empties_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    sz_strings_view_t const zeroed {};
    for (strings_verb_t const verb : strings_verbs_()) {
        strings_device_output_t empty(runtime, verb, 0, 0);
        expect_equal(empty.written(runtime, kernels, verb, zeroed, nullptr, 0), strings_outcome_t {});
    }
    char unregistered = '#';
    strings_verb_t const to_tape {sz_kernel_strings_to_tape_k}, unescape {sz_kernel_strings_unescape_k};
    strings_device_tapes_t const fruits(runtime, {"apple", "kiwi"}), escapes(runtime, {R"(ok\n)", R"(bad\q)"});
    for (char *const payload : {static_cast<char *>(nullptr), &unregistered}) {
        strings_device_output_t gathered(runtime, to_tape, 2, 0), unescaped(runtime, unescape, 2, 0);
        sz_strings_span_t gathered_span = gathered.span(), unescaped_span = unescaped.span();
        gathered_span.data.u32_tape.data = unescaped_span.data.u32_tape.data = payload;
        for (named_strings_t const &layout : fruits.all())
            expect_equal(
                strings_outcome_(kernels, to_tape, layout.view, nullptr, 2, gathered_span, gathered.reports.data(),
                                 gathered.scratch.get(), gathered.scratch_bytes, &runtime),
                strings_outcome_t {sz_success_k, 0, {"", ""}, 9});
        for (named_strings_t const &layout : escapes.all())
            expect_equal(
                strings_outcome_(kernels, unescape, layout.view, nullptr, 2, unescaped_span, unescaped.reports.data(),
                                 unescaped.scratch.get(), unescaped.scratch_bytes, &runtime),
                strings_outcome_t {sz_success_k, 1, {"", ""}, 3});
    }
}

/** A tape for a GPU stream comes from that stream's device with no allocator and from the one given
 *  otherwise, frees the way it was allocated, behind the copies queued on it, and a refused block
 *  leaves it empty. */
inline void check_strings_device_span_allocate_(device_backend_t const &runtime) {
    sz_strings_span_t span;
    if (expect_equal(sz_strings_span_allocate(&span, 3, 12, nullptr, runtime.capabilities, runtime.stream),
                     sz_success_k)) {
#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
        expect_true(device_only_(span.data.u32_tape.offsets) && device_only_(span.data.u32_tape.data));
#endif
        pinned_vector<char> const source = filled_vector(12, 'a', pinned_allocator_<char>(runtime));
        pinned_vector<char> target = filled_vector(12, '#', pinned_allocator_<char>(runtime));
        sz_ptr_t const payload = span.data.u32_tape.data;
        expect_equal(sz_memory_copy_best(payload, source.data(), 12, runtime.capabilities, runtime.stream),
                     sz_success_k);
        expect_equal(sz_memory_copy_best(target.data(), payload, 12, runtime.capabilities, runtime.stream),
                     sz_success_k);
        sz_strings_span_free(&span, nullptr, runtime.capabilities, runtime.stream);
        expect_true(span.count == 0 && span.data.u32_tape.offsets == nullptr);
        join_(runtime, runtime.stream);
        expect_true(std::equal(target.begin(), target.end(), source.begin()));
    }
    sz_allocator_t pinned = runtime.pinned;
    if (expect_equal(sz_strings_span_allocate(&span, 3, 12, &pinned, runtime.capabilities, runtime.stream),
                     sz_success_k)) {
#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
        expect_true(!device_only_(span.data.u32_tape.offsets));
#endif
        sz_strings_span_free(&span, &pinned, runtime.capabilities, runtime.stream);
    }
    sz_allocator_t refusing = refusing_c_allocator();
    expect_equal(sz_strings_span_allocate(&span, 3, 12, &refusing, runtime.capabilities, runtime.stream),
                 sz_bad_alloc_k);
    expect_true(span.count == 0 && span.data.u32_tape.offsets == nullptr);
}

/** The owning unescape sizes its column through the stream, from a device tape and from a pinned
 *  one a gather queued on that stream still writes, returning the strings whole, or naming the
 *  first malformed one and keeping no column. */
template <sz_capability_t vendor_>
void check_strings_device_owning_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    strings_device_tapes_t const escapes(runtime, {R"(ok\n)", "\\u00e9", R"(bad\q)", "never"});
    sz_strings_view_t const device_view = escapes.all().front().view;
    auto const stream = sz::stream<vendor_>::from_raw(runtime.capabilities, runtime.stream);
    for (sz_size_t const count : {2, 4}) {
        strings_device_output_t queued(runtime, {sz_kernel_strings_to_tape_k}, count, 64);
        sz_strings_span_t const queued_span = queued.span();
        expect_equal(kernels.to_tape(&device_view, nullptr, count, &queued_span, queued.scratch.get(),
                                     queued.scratch_bytes, runtime.stream),
                     sz_success_k);
        sz_strings_view_t queued_view, prefix = device_view;
        sz_strings_from_span(&queued_span, &queued_view);
        prefix.count = count;
        for (sz_strings_view_t const &input : {queued_view, prefix}) {
            std::size_t malformed_index = 0;
            auto const [column, status] = sz::strings_unescape(strings_view_t(input), sz_escape_json_k, malformed_index,
                                                               pinned_allocator_<char>(runtime), stream);
            expect_equal(malformed_index, 2);
            expect_equal(status, count == 2 ? status_t::success_k : status_t::invalid_utf8_k);
            expect_equal(strings_in_(column.raw),
                         count == 2 ? std::vector<std::string> {"ok\n", "\xC3\xA9"} : std::vector<std::string> {});
        }
    }
}

/** Every device verb refuses, before writing anything, a workspace one byte off its alignment and
 *  one a byte shorter than its query names. */
inline void check_strings_device_workspaces_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    std::vector<std::string> const strings {"facade", "", "decade"};
    strings_device_tapes_t const tapes(runtime, strings);
    for (strings_verb_t const verb : strings_verbs_())
        for (named_strings_t const &layout : tapes.all()) {
            strings_device_output_t output(runtime, verb, strings.size(), 64);
            auto const refusal = [&](void *workspace, sz_size_t workspace_bytes) {
                return strings_outcome_(kernels, verb, layout.view, nullptr, strings.size(), output.span(),
                                        output.reports.data(), workspace, workspace_bytes, &runtime)
                    .status;
            };
            expect_equal(refusal(output.scratch.get() + 1, output.scratch_bytes), sz_misaligned_k);
            expect_equal(refusal(output.scratch.get(), output.scratch_bytes - 1), sz_unexpected_dimensions_k);
            expect_equal(output.reports[1], STRINGZILLA_SIZE_MAX);
        }
}

/**
 *  @brief Holds one vendor's strings kernels to serial over device-resident tapes: gathering, a
 *      lookup, rows, every escape kind both ways, and every normalization form.
 *
 *  The collections are empty, all empty strings past a block of 64, 65536 strings of up to 6
 *  characters, every seventh empty, past what one rows pass covers on any GPU, and random mixes of
 *  escape-worthy bytes, letters and marks to normalize, empty strings and ill-formed UTF-8.
 *  Unescaping reads both what serial escaped, which succeeds, and the raw strings, which are
 *  malformed somewhere for most kinds.
 */
inline void check_strings_device_equivalence_(split_mix_generator_t &generator, device_backend_t const &runtime,
                                              strings_backend_t const &kernels) {
    std::vector<std::string> characters = alphabet_characters(
        "aZ09 ,;&#%+~-._/<>'\"\\\n\r\t\x01\x1f\x7f\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\xC2\x85\xE2\x80\xAE");
    // Ill-formed bytes, then marks, a syllable, jamo, a ligature, a fraction and an ignorable.
    for (char const *character :
         {"\xFF", "\xC0", "\x80", "\xED\xA0", "\xCC\x81", "\xCC\x96", "\xC3\x9F", "\xEA\xB0\x80", "\xE1\x84\x80",
          "\xE1\x85\xA1", "\xEF\xAC\x81", "\xC2\xBD", "\xE2\x84\xAB", "\xC2\xAD"})
        characters.push_back(character);
    characters.push_back(std::string(1, '\0'));

    std::vector<std::vector<std::string>> collections {{}, std::vector<std::string>(70), {"ok", "%41%zz"}};
    std::vector<std::string> &short_strings = collections.emplace_back(65536);
    for (std::size_t index = 0; index != short_strings.size(); ++index)
        for (std::size_t repeat = 0; repeat != index % 7; ++repeat)
            short_strings[index] += characters[index % characters.size()];
    std::uniform_int_distribution<std::size_t> count_distribution(1, 300), length_distribution(0, 40);
    for (std::size_t iteration = 0; iteration != scaled_iterations(2); ++iteration) {
        std::vector<std::string> strings(count_distribution(generator));
        for (std::string &string : strings) {
            std::size_t const length = length_distribution(generator);
            string = random_string(generator, length == 40 ? 300 : length, characters);
        }
        collections.push_back(std::move(strings));
    }

    for (std::vector<std::string> const &strings : collections) {
        // Up to twice as many indices as strings, repeating some and skipping others, where the
        // device reads them.
        pinned_vector<sz_size_t> order(pinned_allocator_<sz_size_t>(runtime));
        if (!strings.empty()) {
            expect_equal(order.resize_uninitialized(1 + generator() % (2 * strings.size())), status_t::success_k);
            for (sz_size_t &index : order) index = generator() % strings.size();
        }
        check_strings_device_rows_(runtime, kernels, strings, order);
        for (strings_verb_t const verb : strings_verbs_()) {
            check_strings_device_verb_(runtime, kernels, verb, strings, order);
            if (verb.kernel != sz_kernel_strings_unescape_k) continue;
            check_strings_device_verb_(runtime, kernels, verb,
                                       strings_input_for_(strings_serial_backend_(), verb, strings), order);
        }
    }
}

/** Every device verb refuses an accessor, host memory for the output tape or the report words, and
 *  a tape of too few offsets, before writing anything; a payload too short keeps the longest prefix
 *  of whole strings and names the bytes all need, and an unescape names its first malformed string
 *  by index alone; a lookup maps a device tape in place, leaving its offsets, or no byte of one
 *  whose last offset passes its payload, naming that offset; and an escape, the unescape and the
 *  rows reading its output queue back to back on one stream, joined once. */
inline void check_strings_device_safety_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    std::vector<std::string> const strings {"facade", "", "decade"}; // Hex too, so every verb reaches its output
    strings_device_tapes_t const tapes(runtime, strings);
    sz_strings_view_t const accessor = strings_from_(strings);
    for (strings_verb_t const verb : strings_verbs_()) {
        strings_device_output_t output(runtime, verb, strings.size(), 64),
            short_offsets(runtime, verb, strings.size() - 1, 64);
        tape_buffers_t host_tape(strings.size(), 64);
        expect_equal(output.written(runtime, kernels, verb, accessor, nullptr, strings.size()).status,
                     sz_device_memory_mismatch_k);
        for (named_strings_t const &layout : tapes.all()) {
            sz_size_t host_reports[2];
            expect_equal(strings_outcome_(kernels, verb, layout.view, nullptr, strings.size(), host_tape.span(),
                                          output.reports.data(), output.scratch.get(), output.scratch_bytes, &runtime)
                             .status,
                         sz_device_memory_mismatch_k);
            // Only unescape writes a word, its malformed index, so only it refuses one
            // in pageable memory.
            if (verb.kernel == sz_kernel_strings_unescape_k)
                expect_equal(strings_outcome_(kernels, verb, layout.view, nullptr, strings.size(), output.span(),
                                              host_reports, output.scratch.get(), output.scratch_bytes, &runtime)
                                 .status,
                             sz_device_memory_mismatch_k);
            expect_equal(short_offsets.written(runtime, kernels, verb, layout.view, nullptr, strings.size()).status,
                         sz_unexpected_dimensions_k);
            expect_true(short_offsets.reports[1] == STRINGZILLA_SIZE_MAX && output.reports[1] == STRINGZILLA_SIZE_MAX);
        }
    }
    pinned_vector<char> rows_data = filled_vector(3 * 8, '#', pinned_allocator_<char>(runtime));
    pinned_vector<sz_size_t> longest = filled_vector(1, 0, pinned_allocator_<sz_size_t>(runtime));
    sz_strings_rows_t const rows {rows_data.data(), 8, 8};
    expect_equal(kernels.to_rows(&accessor, nullptr, strings.size(), &rows, longest.data(), runtime.stream),
                 sz_device_memory_mismatch_k);
    expect_true(std::all_of(rows_data.begin(), rows_data.end(), [](char byte) { return byte == '#'; }));

    strings_verb_t const to_tape {sz_kernel_strings_to_tape_k}, unescape {sz_kernel_strings_unescape_k};
    strings_device_tapes_t const fruits(runtime, {"apple", "", "cherry", "kiwi"}),
        escapes(runtime, {R"(ok\n)", "\\u00e9", R"(bad\q)", "never"});
    for (named_strings_t const &layout : fruits.all()) {
        strings_device_output_t short_payload(runtime, to_tape, 4, 10);
        expect_equal(short_payload.written(runtime, kernels, to_tape, layout.view, nullptr, 4),
                     strings_outcome_t {sz_success_k, 0, {"apple", "", "", ""}, 15});
    }
    for (named_strings_t const &layout : escapes.all()) {
        strings_device_output_t malformed(runtime, unescape, 4, 64);
        expect_equal(malformed.written(runtime, kernels, unescape, layout.view, nullptr, 4),
                     strings_outcome_t {sz_success_k, 2, {"ok\n", "\xC3\xA9", "", ""}, 0});
    }

    strings_verb_t const lookup {sz_kernel_strings_lookup_k};
    strings_device_output_t own(runtime, lookup, strings.size(), 12);
    std::memcpy(own.payload.data(), "facadedecade", 12);
    own.offsets[0] = 0, own.offsets[1] = 6, own.offsets[2] = 6, own.offsets[3] = 12;
    sz_strings_span_t const own_span = own.span();
    sz_strings_view_t own_view;
    sz_strings_from_span(&own_span, &own_view);
    char upper[256], unregistered = '#';
    sz_strings_lookup_init_upper(upper);
    for (sz_size_t const capacity : {0, 11}) {
        // The tape is checked, not the strings it aliases, so an empty payload may point anywhere.
        sz_strings_span_t short_span = own_span;
        short_span.payload_bytes = capacity;
        if (!capacity) short_span.data.u32_tape.data = &unregistered;
        sz_strings_view_t short_view;
        sz_strings_from_span(&short_span, &short_view);
        // In place past its payload, a device maps no byte, as it cannot refuse once enqueued.
        expect_equal(kernels.lookup(&short_view, nullptr, strings.size(), upper, &short_span, own.scratch.get(),
                                    own.scratch_bytes, runtime.stream),
                     sz_success_k);
        join_(runtime, runtime.stream);
        expect_true(std::string_view(own.payload.data(), 12) == "facadedecade" && unregistered == '#');
        expect_true(own.offsets[0] == 0 && own.offsets[1] == 6 && own.offsets[2] == 6 && own.offsets[3] == 12);
    }
    strings_layouts_t const host(strings);
    expect_equal(own.written(runtime, kernels, lookup, own_view, nullptr, strings.size()),
                 strings_bounded_(strings_serial_backend_(), lookup, host.u32_tape(), nullptr, strings.size()));
    sz_size_t const order[] = {2, 1, 0};
    pinned_vector<sz_size_t> pinned_order = copied_vector({order, order + 3}, pinned_allocator_<sz_size_t>(runtime));
    expect_equal(own.written(runtime, kernels, lookup, own_view, pinned_order.data(), strings.size()).status,
                 sz_unexpected_dimensions_k);

    for (sz_escape_kind_t const kind : escape_kinds_) {
        strings_device_output_t escaped(runtime, {sz_kernel_strings_escape_k, kind}, strings.size(), 64),
            recovered(runtime, {sz_kernel_strings_unescape_k, kind}, strings.size(), 64);
        sz_strings_span_t const escaped_span = escaped.span(), recovered_span = recovered.span();
        sz_strings_view_t escaped_view;
        sz_strings_from_span(&escaped_span, &escaped_view);
        std::array<named_strings_t, 2> const layouts = tapes.all();
        sz_strings_view_t const input = layouts.front().view;
        strings_layouts_t const serial_escaped(strings_bounded_(strings_serial_backend_(),
                                                                {sz_kernel_strings_escape_k, kind}, host.u32_tape(),
                                                                nullptr, strings.size())
                                                   .strings);
        sz_strings_view_t const serial_escaped_view = serial_escaped.u32_tape();
        std::vector<char> expected_rows_data(rows_data.size(), '#');
        sz_strings_rows_t const expected_rows {expected_rows_data.data(), rows.stride, rows.width};
        sz_size_t expected_longest = 0;
        expect_equal(strings_serial_backend_().to_rows(&serial_escaped_view, nullptr, strings.size(), &expected_rows,
                                                       &expected_longest, nullptr),
                     sz_success_k);
        std::fill(rows_data.begin(), rows_data.end(), '#');
        longest[0] = STRINGZILLA_SIZE_MAX;
        expect_equal(kernels.escape(&input, nullptr, strings.size(), kind, &escaped_span, escaped.scratch.get(),
                                    escaped.scratch_bytes, runtime.stream),
                     sz_success_k);
        expect_equal(kernels.unescape(&escaped_view, nullptr, strings.size(), kind, &recovered_span,
                                      recovered.reports.data() + 1, recovered.scratch.get(), recovered.scratch_bytes,
                                      runtime.stream),
                     sz_success_k);
        expect_equal(kernels.to_rows(&escaped_view, nullptr, strings.size(), &rows, longest.data(), runtime.stream),
                     sz_success_k);
        join_(runtime, runtime.stream);
        expect_equal(recovered.reports[1], strings.size());
        expect_equal(strings_in_(recovered_span), strings);
        expect_true(std::equal(rows_data.begin(), rows_data.end(), expected_rows_data.begin()) &&
                    longest[0] == expected_longest);
    }
}

/** Rows of 200 calls queued on one stream and joined once, each call into its own pinned slice
 *  and longest word, all matching serial. */
inline void check_strings_device_queued_(device_backend_t const &runtime, strings_backend_t const &kernels) {
    std::vector<std::string> const strings {"facade", "", "decade"};
    strings_layouts_t const host(strings);
    sz_strings_view_t const host_view = host.u32_tape();
    strings_device_tapes_t const tapes(runtime, strings);
    sz_strings_view_t const device_view = tapes.all().front().view;
    sz_size_t const calls = 200, width = 7, stride = 8, slice = strings.size() * stride;
    std::vector<char> expected(slice, '#');
    sz_strings_rows_t const expected_rows {expected.data(), stride, width};
    sz_size_t expected_longest = 0;
    expect_equal(strings_serial_backend_().to_rows(&host_view, nullptr, strings.size(), &expected_rows,
                                                   &expected_longest, nullptr),
                 sz_success_k);
    pinned_vector<char> written = filled_vector(calls * slice, '#', pinned_allocator_<char>(runtime));
    pinned_vector<sz_size_t> longest = filled_vector(calls, 0, pinned_allocator_<sz_size_t>(runtime));
    for (sz_size_t call = 0; call != calls; ++call) {
        sz_strings_rows_t const rows {written.data() + call * slice, stride, width};
        expect_equal(
            kernels.to_rows(&device_view, nullptr, strings.size(), &rows, longest.data() + call, runtime.stream),
            sz_success_k);
    }
    join_(runtime, runtime.stream);
    for (sz_size_t call = 0; call != calls; ++call)
        if (!std::equal(expected.begin(), expected.end(), written.begin() + call * slice) ||
            longest[call] != expected_longest)
            fail_backend_(kernels.name,
                          fmt::format("rows of call {} of {} queued unjoined differ from serial", call, calls).c_str());
}

#pragma endregion Strings Checks

#pragma region Drivers

/** Registers the Levenshtein checks of one vendor's kernels, of one tier's, or of the dispatch
 *  points, behind @p gate . */
inline void check_device_levenshtein_(capability_gate_t const &gate, auto const &backend) {
    run_test_case(fmt::format("check_levenshtein_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] {
                      check_levenshtein_device_equivalence_(backend, levenshtein_device_alphabet_t::bytes_k,
                                                            sz_levenshtein_bytes_k);
                      check_levenshtein_device_equivalence_(backend, levenshtein_device_alphabet_t::runes_k,
                                                            sz_levenshtein_runes_k);
                      check_levenshtein_device_equivalence_(backend, levenshtein_device_alphabet_t::bytes_k,
                                                            sz_levenshtein_runes_k);
                  }));
    run_test_case(fmt::format("check_levenshtein_device_short_queries_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_levenshtein_device_short_queries_(generator, backend);
                  }));
    run_test_case(fmt::format("check_levenshtein_device_mixed_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_levenshtein_device_mixed_(backend); }));
    run_test_case(fmt::format("check_levenshtein_device_skewed_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_levenshtein_device_skewed_(generator, backend, levenshtein_device_alphabet_t::bytes_k);
                      check_levenshtein_device_skewed_(generator, backend, levenshtein_device_alphabet_t::runes_k);
                  }));
    run_test_case(fmt::format("check_levenshtein_device_layouts_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_levenshtein_device_layouts_(backend); }));
#if STRINGZILLA_ARCH_CUDA_
    run_test_case(fmt::format("check_levenshtein_device_warmed_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_levenshtein_device_warmed_(backend); }));
#endif
#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
    run_test_case(fmt::format("check_levenshtein_device_replay_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_levenshtein_device_replay_(backend); }));
#endif
    run_test_case(fmt::format("check_levenshtein_device_memory_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_levenshtein_device_memory_safety_(generator, backend);
                  }));
}

/** Registers the N-grams checks of one vendor's kernels, of one tier's, or of the dispatch
 *  points, behind @p gate . */
inline void check_device_ngrams_(capability_gate_t const &gate, auto const &backend) {
    run_test_case(fmt::format("check_ngrams_overlaps_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_ngrams_overlaps_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_ngrams_overlaps_device_skewed_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_ngrams_overlaps_device_skewed_(generator, backend);
                  }));
    run_test_case(fmt::format("check_ngrams_overlaps_device_memory_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_ngrams_overlaps_device_memory_safety_(generator, backend);
                      check_ngrams_overlaps_device_width_safety_(generator, backend);
                      check_ngrams_overlaps_device_past_query_(generator, backend);
                  }));
    run_test_case(fmt::format("check_ngrams_sketches_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_ngrams_sketches_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_ngrams_sketches_device_memory_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_ngrams_sketches_device_memory_safety_(generator, backend);
                  }));
}

/** Registers the substrings checks of one vendor's kernels, of one tier's, or of the dispatch
 *  points, behind @p gate . */
inline void check_device_substrings_(capability_gate_t const &gate, auto const &backend) {
    run_test_case(fmt::format("check_substrings_device_unit_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_substrings_device_unit_(backend); }));
    run_test_case(fmt::format("check_substrings_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_substrings_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_substrings_device_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_substrings_device_safety_(backend); }));
    run_test_case(fmt::format("check_substrings_device_truncated_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_substrings_device_truncated_(backend); }));
    run_test_case(fmt::format("check_substrings_device_streams_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_substrings_device_streams_(backend); }));
#if STRINGZILLA_ARCH_CUDA_
    run_test_case(fmt::format("check_substrings_device_warmed_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_substrings_device_warmed_(backend); }));
#endif
#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
    run_test_case(fmt::format("check_substrings_device_replay_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_substrings_device_replay_(backend); }));
#endif
}

/** Registers the regex checks of one vendor's kernels, or of the dispatch points, behind
 *  @p gate. */
inline void check_device_regex_(capability_gate_t const &gate, auto const &backend) {
    run_test_case(fmt::format("check_regex_device_unit_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_unit_(backend); }));
    run_test_case(fmt::format("check_regex_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_regex_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_regex_device_unbalanced_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_regex_device_unbalanced_(generator, backend);
                  }));
    run_test_case(fmt::format("check_regex_device_segments_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_regex_device_segments_(generator, backend);
                  }));
    run_test_case(fmt::format("check_regex_device_pike_batch_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_regex_device_pike_batch_(generator, backend);
                  }));
    run_test_case(fmt::format("check_regex_device_retries_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_regex_device_retries_(generator, backend);
                  }));
    run_test_case(fmt::format("check_regex_device_spans_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_spans_(backend); }));
    run_test_case(fmt::format("check_regex_device_uncased_spans_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_uncased_spans_(backend); }));
    run_test_case(fmt::format("check_regex_device_pike_ends_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_pike_ends_(backend); }));
    run_test_case(fmt::format("check_regex_device_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_safety_(backend); }));
    run_test_case(fmt::format("check_regex_device_threads_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_threads_(backend); }));
#if STRINGZILLA_ARCH_CUDA_
    run_test_case(fmt::format("check_regex_device_warmed_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_warmed_(backend); }));
#endif
#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
    run_test_case(fmt::format("check_regex_device_replay_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_regex_device_replay_(backend); }));
#endif
}

/** Registers the subdocuments checks of a vendor's kernels, or of dispatch points, behind
 *  @p gate. */
inline void check_device_subdocuments_(capability_gate_t const &gate, auto const &backend) {
    run_test_case(fmt::format("check_subdocuments_device_unit_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_subdocuments_device_unit_(backend); }));
    run_test_case(fmt::format("check_subdocuments_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_subdocuments_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_subdocuments_device_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_subdocuments_device_safety_(backend); }));
}

/** Registers the strings checks of one vendor's kernels behind @p gate , which no tier narrows. */
template <sz_capability_t vendor_>
void check_device_strings_(capability_gate_t const &gate, device_backend_t const &runtime,
                           strings_backend_t const &kernels) {
    run_test_case(fmt::format("check_strings_device_span_allocate_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_span_allocate_(runtime); }));
    run_test_case(fmt::format("check_strings_device_equivalence_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&](split_mix_generator_t &generator) {
                      check_strings_device_equivalence_(generator, runtime, kernels);
                  }));
    run_test_case(fmt::format("check_strings_device_safety_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_safety_(runtime, kernels); }));
    run_test_case(fmt::format("check_strings_device_overlaps_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_overlaps_(runtime, kernels); }));
    run_test_case(fmt::format("check_strings_device_empties_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_empties_(runtime, kernels); }));
    run_test_case(fmt::format("check_strings_device_long_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_long_(runtime, kernels); }));
    run_test_case(fmt::format("check_strings_device_queued_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_queued_(runtime, kernels); }));
    run_test_case(fmt::format("check_strings_device_owning_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_owning_<vendor_>(runtime, kernels); }));
    run_test_case(fmt::format("check_strings_device_workspaces_({})", kernels.name), gate,
                  with_rewound_arena_(runtime, [&] { check_strings_device_workspaces_(runtime, kernels); }));
}

/** Multi-state SHA-256 on the device against serial, with half the lanes carrying a buffered prefix
 *  from an earlier call, so the head, body and tail paths all run. */
inline void check_sha256_multistate_device_equivalence_(split_mix_generator_t &generator, auto const &backend) {
    device_backend_t const &runtime = backend.runtime;
    sz_size_t const lanes_count = (sz_size_t)scaled_iterations(4096);
    fuzzy_config_t config;
    config.batch_size = (std::size_t)lanes_count;
    config.min_string_length = 0;
    config.max_string_length = 4 * STRINGZILLA_SHA256_BLOCK_LENGTH + 3;
    std::vector<std::string> messages, prefixes;
    randomize_strings(generator, config, messages);
    config.max_string_length = STRINGZILLA_SHA256_BLOCK_LENGTH - 1;
    randomize_strings(generator, config, prefixes);

    std::vector<sz_string_view_t> views(lanes_count);
    for (sz_size_t lane = 0; lane != lanes_count; ++lane) views[lane] = {messages[lane].data(), messages[lane].size()};
    pinned_strings_t const staged = staged_(runtime, views);
    sz_strings_view_t const texts_strings = uploaded_(runtime, staged.view().raw);
    pinned_vector<sz_sha256_state_t> states = filled_vector(lanes_count, {},
                                                            pinned_allocator_<sz_sha256_state_t>(runtime));
    pinned_vector<sz_u8_t> digests = filled_vector(lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH, {},
                                                   pinned_allocator_<sz_u8_t>(runtime));
    std::vector<sz_sha256_state_t> expected(lanes_count);
    std::vector<sz_u8_t> expected_digests(lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH);
    for (sz_size_t lane = 0; lane != lanes_count; ++lane) {
        expect_equal(sz_sha256_state_init_serial(&expected[lane], nullptr), sz_success_k);
        if (lane % 2)
            expect_equal(
                sz_sha256_state_update_serial(&expected[lane], prefixes[lane].data(), prefixes[lane].size(), nullptr),
                sz_success_k);
        states[lane] = expected[lane];
    }

    expect_equal(backend.sha256_multistate_update(states.data(), &texts_strings, runtime.stream), sz_success_k);
    expect_equal(backend.sha256_multistate_digest(states.data(), lanes_count, digests.data(), runtime.stream),
                 sz_success_k);
    expect_equal(sz_stream_synchronize_best(runtime.capabilities, runtime.stream), sz_success_k);
    for (sz_size_t lane = 0; lane != lanes_count; ++lane)
        expect_equal(
            sz_sha256_state_update_serial(&expected[lane], messages[lane].data(), messages[lane].size(), nullptr),
            sz_success_k);
    expect_equal(sz_sha256_multistate_digest_serial(expected.data(), lanes_count, expected_digests.data(), nullptr),
                 sz_success_k);
    expect_equal(std::memcmp(digests.data(), expected_digests.data(), expected_digests.size()), 0,
                 "Device multi-state SHA-256 disagreed with serial");
}

/** An empty tape is a no-op, and strings the device cannot address are refused, not read. */
inline void check_sha256_multistate_device_safety_(auto const &backend) {
    sz_stream_t const stream = backend.runtime.stream;
    sz_strings_view_t const empty {};
    expect_equal(backend.sha256_multistate_update(nullptr, &empty, stream), sz_success_k);
    expect_equal(backend.sha256_multistate_digest(nullptr, 0, nullptr, stream), sz_success_k);

    std::array<sz_string_view_t, 2> const views {sz_string_view_t {"abc", 3}, {"", 0}};
    sz_strings_view_t host {};
    sz_strings_from_string_views(views.data(), views.size(), &host);
    std::array<sz_sha256_state_t, 2> states {};
    std::array<sz_u8_t, 2 * STRINGZILLA_SHA256_DIGEST_LENGTH> digests {};
    expect_equal(backend.sha256_multistate_update(states.data(), &host, stream), sz_device_memory_mismatch_k);
    expect_equal(backend.sha256_multistate_digest(states.data(), states.size(), digests.data(), stream),
                 sz_device_memory_mismatch_k);
}

/** Registers every check of one vendor's kernels, or of the dispatch points, behind @p gate . */
inline void check_device_kernels_(capability_gate_t const &gate, auto const &backend) {
    check_device_levenshtein_(gate, backend);
    check_device_ngrams_(gate, backend);
    check_device_substrings_(gate, backend);
    check_device_regex_(gate, backend);
    check_device_subdocuments_(gate, backend);
    run_test_case(fmt::format("check_utf8_uncased_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_utf8_uncased_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_utf8_uncased_device_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_utf8_uncased_device_safety_(generator, backend);
                  }));
    run_test_case(fmt::format("check_utf8_normalize_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_utf8_normalize_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_utf8_normalize_device_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_utf8_normalize_device_safety_(generator, backend);
                  }));
    run_test_case(fmt::format("check_sha256_multistate_device_equivalence_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&](split_mix_generator_t &generator) {
                      check_sha256_multistate_device_equivalence_(generator, backend);
                  }));
    run_test_case(fmt::format("check_sha256_multistate_device_safety_({})", backend.name), gate,
                  with_rewound_arena_(backend.runtime, [&] { check_sha256_multistate_device_safety_(backend); }));
}

/** The dispatching entry points, over the capabilities of the device the checks launch on, and the
 *  refusals and asynchrony only a dispatch point's engine init promises. */
inline void test_cross_dispatch_device(device_backend_t const &runtime) {
    sz_capability_t const capabilities = runtime.capabilities;
    // Only a group that has the kernel gets a dispatch point.
    auto const offered = [capabilities](sz_kernel_kind_t kind) {
        sz_kernel_punned_t kernel = nullptr;
        sz_capability_t capability = 0;
        return sz_find_kernel_punned(kind, capabilities, &kernel, &capability) == sz_success_k;
    };
    device_kernels const dispatched {"dispatched",
                                     runtime,
                                     sz_levenshtein_distances,
                                     sz_ngrams_overlaps,
                                     sz_ngrams_sketches,
                                     offered(sz_kernel_substrings_contains_k) ? sz_substrings_contains : nullptr,
                                     sz_substrings_counts,
                                     sz_substrings_search,
                                     sz_substrings_replace,
                                     sz_substrings_bm25_scores,
                                     offered(sz_kernel_regex_contains_k) ? sz_regex_contains : nullptr,
                                     sz_regex_counts,
                                     sz_regex_search,
                                     sz_regex_replace,
                                     sz_regex_extract,
                                     offered(sz_kernel_subdocuments_contains_k) ? sz_subdocuments_contains : nullptr,
                                     sz_subdocuments_counts,
                                     sz_subdocuments_search,
                                     gpu_best<sz_utf8_uncased_fold_best>(capabilities),
                                     gpu_best<sz_utf8_normalize_best>(capabilities),
                                     gpu_best<sz_sha256_multistate_update_best>(capabilities),
                                     gpu_best<sz_sha256_multistate_digest_best>(capabilities),
                                     gpu_best<sz_levenshtein_engine_init>(capabilities),
                                     sz_levenshtein_distances_workspace,
                                     gpu_best<sz_ngrams_engine_init>(capabilities),
                                     sz_ngrams_overlaps_workspace,
                                     sz_ngrams_sketches_workspace,
                                     gpu_best<sz_substrings_engine_init>(capabilities),
                                     sz_substrings_workspace,
                                     gpu_best<sz_regex_engine_init>(capabilities),
                                     sz_regex_workspace,
                                     gpu_best<sz_subdocuments_engine_init>(capabilities),
                                     sz_subdocuments_workspace};
    capability_gate_t const gate(runtime.capabilities, runtime.capabilities);
    check_device_kernels_(gate, dispatched);
    run_test_case("check_levenshtein_device_threads_(dispatched)", gate,
                  with_rewound_arena_(runtime, [&] { check_levenshtein_device_threads_(dispatched); }));
    run_test_case("check_levenshtein_device_deferred_free_(dispatched)", gate,
                  with_rewound_arena_(runtime, [&] { check_levenshtein_device_deferred_free_(dispatched); }));
    run_test_case("check_ngrams_overlaps_device_streams_(dispatched)", gate,
                  with_rewound_arena_(runtime, [&](split_mix_generator_t &generator) {
                      check_ngrams_overlaps_device_streams_(generator, dispatched);
                  }));
}

#pragma endregion Drivers

} // namespace ashvardanian::stringzilla::test

#endif // STRINGZILLA_TEST_CROSS_DEVICE_HPP_
