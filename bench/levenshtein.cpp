/**
 *  @file bench/levenshtein.cpp
 *  @author Ash Vardanian
 *  @date September 6, 2023
 *  @brief Benchmarks for Levenshtein edit distances under unit costs.
 *
 *  Times the engine's verbs over the multilingual lines, which pick their kernel from the CPU's
 *  capabilities. The cross files compare public capability kernels with the serial baseline.
 *
 *  Compute-bound: Myers' algorithm costs one word-step per query word per candidate byte, so a 64
 *  MB slice exercises every path while each call samples only what it needs.
 *
 *  Two shapes are measured, byte-level and rune-level alike, every candidate at its own length:
 *  - @c sz_levenshtein_engine_init plus one round over a single pair, which is what a caller
 *    scoring one pair pays: a batch of one, prepared and released around the round;
 *  - @c sz_levenshtein_distances from a prepared batch of queries against the next
 *    @c STRINGWARS_BATCH_PER_CORE tokens - by default as many median tokens as fill a 32 KB L1 - at
 *    two query lengths, the slice's median and the 1024 bytes whose match masks fill that L1, on
 *    every compiled backend. The batch is prepared once per arm, so what the arm times is the sweep
 *    and not the preparation the engine exists to hoist.
 *
 *  Every arm's name carries its query length, as `:q117`. Throughput is reported as Cell Updates
 *  Per Second @b (CUPS): the query's length times the candidates' lengths.
 *
 *  Here are a few build & run commands:
 *
 *  @code{.sh}
 *  cmake -D STRINGZILLA_BUILD_BENCH=1 -D CMAKE_BUILD_TYPE=Release -B build_release
 *  cmake --build build_release --config Release --target stringzilla_bench
 *  STRINGWARS_DATASET=xlsum.csv STRINGWARS_TOKENS=lines STRINGWARS_FILTER=levenshtein \
 *  build_release/stringzilla_bench
 *  @endcode
 */
#include <stdexcept>   // `std::runtime_error`
#include <string>      // `std::string`
#include <string_view> // `std::string_view`

#include <fmt/format.h> // `fmt::format`

#include "cross.hpp" // `levenshtein_distances_from_sz`

namespace ashvardanian::stringzilla::bench {

#pragma region One Pair

/** One pair per call through a batch of one: the preparation and round a caller pays together. */
struct levenshtein_pair_from_sz {

    /** The tokens the pair is drawn from. */
    corpus_t const &corpus;

    /** Bytes the query is clamped to. */
    std::size_t query_bytes;

    /** Whether the distance counts bytes or runes. */
    sz_levenshtein_symbol_t symbol;

    levenshtein_pair_from_sz(corpus_t const &corpus, std::size_t query_bytes, sz_levenshtein_symbol_t symbol)
        : corpus(corpus), query_bytes(query_bytes), symbol(symbol) {}

    call_result_t operator()(std::size_t token_index) {
        std::string_view const query = std::string_view(corpus.tokens[token_index]).substr(0, query_bytes);
        std::string_view const candidate = corpus.tokens[(token_index + 1) % corpus.tokens.size()];
        sz_string_view_t const query_view {query.data(), query.size()};
        sz_string_view_t const candidate_view {candidate.data(), candidate.size()};
        sz_strings_view_t queries, candidates;
        sz_strings_from_string_views(&query_view, 1, &queries);
        sz_strings_from_string_views(&candidate_view, 1, &candidates);

        sz_levenshtein_engine_t engine {};
        if (sz_levenshtein_engine_init(&engine, &queries, symbol, nullptr, cpu_capabilities_enabled(), nullptr) !=
            sz_success_k)
            throw std::runtime_error("The engine could not be prepared.");
        sz_size_t distance = 0;
        sz_workspace_t needed {};
        sz_status_t status = sz_levenshtein_distances_workspace(&engine, 1, candidate.size(), &needed, nullptr);
        heap_vector<sz_byte_t> workspace = filled_vector(needed.device.fastest_bytes, {}, heap_allocator_<sz_byte_t>());
        if (status == sz_success_k)
            status = sz_levenshtein_distances(&engine, &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX, &distance,
                                              sizeof(distance), workspace.data(), workspace.size(), nullptr);
        sz_levenshtein_engine_free(&engine, nullptr);
        if (status != sz_success_k) throw std::runtime_error("The one-pair round failed.");
        return call_result_t(query.size() + candidate.size(), distance, query.size() * candidate.size());
    }
};

/** One-pair shape on the dispatched entry alone, as one pair fills one candidate on any backend. */
void bench_levenshtein_one_pair(environment_t const &env, corpus_t const &corpus, std::size_t query_bytes) {
    print(bench_unary(env, corpus, fmt::format("sz_levenshtein_distances:pair:q{}", query_bytes),
                      levenshtein_pair_from_sz {corpus, query_bytes, sz_levenshtein_bytes_k}));
    print(bench_unary(env, corpus, fmt::format("sz_levenshtein_distances:pair:utf8:q{}", query_bytes),
                      levenshtein_pair_from_sz {corpus, query_bytes, sz_levenshtein_runes_k}));
}

#pragma endregion

#pragma region Cross Product

/** Cross-product verbs at one query length, over bytes and runes, on the engine's kernel. */
void bench_levenshtein_cross_product(environment_t const &env, corpus_t const &corpus, std::size_t query_bytes,
                                     std::size_t candidates) {
    std::optional<row_t> const base = bench_unary(
        env, corpus, fmt::format("sz_levenshtein_distances:q{}", query_bytes),
        levenshtein_distances_from_sz {levenshtein_engine_init_cpu_, sz_levenshtein_distances, corpus, query_bytes,
                                       candidates, sz_levenshtein_bytes_k});
    print(base);
    // The rune rows decode every candidate byte, so their cost over the byte rows is the decoder's.
    print(bench_unary(env, corpus, fmt::format("sz_levenshtein_distances:utf8:q{}", query_bytes),
                      levenshtein_distances_from_sz {levenshtein_engine_init_cpu_, sz_levenshtein_distances, corpus,
                                                     query_bytes, candidates, sz_levenshtein_runes_k}),
          baseline_of(base));
}

#pragma endregion

void bench_levenshtein(environment_t &env) {
    corpus_t const &corpus = env.corpora.multilingual_lines();
    std::size_t const candidates = candidates_per_call(env, corpus);
    fmt::println("Starting Levenshtein benchmarks...");
    bench_levenshtein_one_pair(env, corpus, median_token_bytes(corpus));
    for (std::size_t const query_bytes : levenshtein_query_lengths(corpus))
        bench_levenshtein_cross_product(env, corpus, query_bytes, candidates);
}

} // namespace ashvardanian::stringzilla::bench
