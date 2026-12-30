/**
 *  @file bench/substrings.cuh
 *  @author Ash Vardanian
 *  @date August 8, 2026
 *  @brief Shared code for CPU and GPU multi-pattern search benchmarks: the vocabulary, the corpus,
 *      and the arms.
 */
#pragma once

#include <algorithm>   // `std::sort`
#include <limits>      // `std::numeric_limits`
#include <numeric>     // `std::iota`
#include <optional>    // `std::optional`
#include <random>      // `std::mt19937_64`
#include <set>         // `std::set`
#include <stdexcept>   // `std::runtime_error`
#include <string>      // `std::string`, `std::to_string`
#include <string_view> // `std::string_view`
#include <vector>      // `std::vector`

#include "stringzilla/substrings.h" // `sz_substrings_*`

#include "harness.hpp" // `substrings_prepared_t`

namespace ashvardanian::stringzilla::bench {

#pragma region Vocabulary

/** Which slice of the corpus vocabulary a dictionary was compiled from. */
enum class substrings_slice_t {

    /** The most common one percent, where nearly every byte enters an accepting state. */
    frequent_k,

    /** The least common one percent, where the walk sits near the root and rarely reports. */
    rare_k,

    /** Substrings of the corpus itself, which exist for any alphabet, with words or without. */
    sampled_k,
};

/** The suffix every row of one dictionary carries: its slice, then its case sensitivity. */
static std::string substrings_label(substrings_slice_t slice, sz_case_sensitivity_t sensitivity) {
    char const *const name = slice == substrings_slice_t::frequent_k ? ":frequent"
                             : slice == substrings_slice_t::rare_k   ? ":rare"
                                                                     : ":sampled";
    return std::string(name) + (sensitivity == sz_uncased_k ? ":uncased" : ":cased");
}

/** The suffix a row carries for the overlap policy it ran under. */
static char const *substrings_policy_name(sz_substrings_overlap_policy_t policy) {
    switch (policy) {
    case sz_substrings_overlapping_k: return ":overlapping";
    case sz_substrings_leftmost_longest_k: return ":longest";
    case sz_substrings_leftmost_first_k: return ":first";
    }
    return ":unknown";
}

/** Every overlap policy, all of which counting and reporting accept. */
static sz_substrings_overlap_policy_t const substrings_policies_k[] = {
    sz_substrings_overlapping_k, sz_substrings_leftmost_longest_k, sz_substrings_leftmost_first_k};

/** The leftmost policies, the only ones a substitution accepts. */
static sz_substrings_overlap_policy_t const substrings_leftmost_policies_k[] = {sz_substrings_leftmost_longest_k,
                                                                                sz_substrings_leftmost_first_k};

/** Whether the filter keeps any row over the slice @p label, every row named after its verb, then
 *  @p kit, like @c _haswell, then the slice and the policy, so an unwanted slice is never drawn. */
inline bool substrings_selects(environment_t const &env, std::string_view kit, std::string const &label) {
    auto const selects = [&](char const *verb, char const *policy) {
        return env.settings.regex_filter.selects(fmt::format("sz_substrings_{}{}{}{}", verb, kit, label, policy));
    };
    for (sz_substrings_overlap_policy_t const policy : substrings_policies_k)
        if (selects("counts", substrings_policy_name(policy)) || selects("search", substrings_policy_name(policy)))
            return true;
    for (sz_substrings_overlap_policy_t const policy : substrings_leftmost_policies_k)
        if (selects("replace", substrings_policy_name(policy))) return true;
    return selects("bm25_scores", "") || selects("engine_init", "");
}

/** Shortest word admitted: anything under three bytes matches at nearly every position and measures
 *  the reporting path rather than the automaton. */
static constexpr std::size_t substrings_min_word_bytes_k = 3;

/** Longest word admitted: longer whitespace-cut tokens are unsegmented CJK runs or URLs. */
static constexpr std::size_t substrings_max_word_bytes_k = 32;

/** Fraction of the frequency-ordered vocabulary discarded from the top as stopwords. */
static constexpr double substrings_frequent_cutoff_k = 0.01;

/** Occurrences a term needs to be admitted; a hapax is mostly OCR noise no haystack meets twice. */
static constexpr std::size_t substrings_minimum_occurrences_k = 2;

/** Needles a sampled slice draws, and the span of their lengths in bytes. */
static constexpr std::size_t substrings_sampled_needles_k = 1000;
static constexpr std::size_t substrings_sampled_min_bytes_k = 4, substrings_sampled_max_bytes_k = 16;

/** Distinct substrings of haystacks at seeded random positions, so any corpus yields needles. */
static std::vector<std::string> substrings_sampled(environment_t const &env, corpus_t const &corpus) {
    std::mt19937_64 generator(env.settings.seed);
    std::set<std::string> distinct;
    std::size_t attempts = 0;
    while (distinct.size() != substrings_sampled_needles_k && attempts++ != 64 * substrings_sampled_needles_k) {
        token_view_t const token = corpus.tokens[generator() % corpus.tokens.size()];
        std::size_t const length = substrings_sampled_min_bytes_k +
                                   generator() % (substrings_sampled_max_bytes_k - substrings_sampled_min_bytes_k + 1);
        if (token.size() < length) continue;
        distinct.emplace(token.data() + generator() % (token.size() - length + 1), length);
    }
    return {distinct.begin(), distinct.end()};
}

/**
 *  @brief The dataset's distinct words seen at least @c substrings_minimum_occurrences_k times,
 *      most frequent first and by content within a count, which every word slice is a window of.
 *
 *  Drawn from the dataset's words whatever tokenization shapes the haystacks, so a line search and
 *  a word search draw needles from the same vocabulary. Sorting every word is most of a draw, so a
 *  caller ranks once and cuts every word slice it needs from the same ranking.
 */
struct substrings_ranking_t {

    /** The kept words in rank order, viewing the corpus. */
    std::vector<std::string_view> words;

    /** Distinct words of any count, hapax included, which the frequent cutoff is a fraction of. */
    std::size_t distinct_total = 0;

    explicit substrings_ranking_t(corpus_t const &corpus) {
        std::vector<std::string_view> occurrences;
        {
            tokens_t const tokenized = tokenize(corpus.dataset);
            occurrences.reserve(tokenized.size());
            for (token_view_t const word : tokenized)
                if (word.size() >= substrings_min_word_bytes_k && word.size() <= substrings_max_word_bytes_k)
                    occurrences.push_back(word);
        }
        std::sort(occurrences.begin(), occurrences.end());
        std::vector<std::size_t> frequencies;
        for (std::size_t position = 0; position != occurrences.size();) {
            std::size_t run = position + 1;
            while (run != occurrences.size() && occurrences[run] == occurrences[position]) ++run;
            ++distinct_total;
            if (run - position >= substrings_minimum_occurrences_k)
                words.push_back(occurrences[position]), frequencies.push_back(run - position);
            position = run;
        }

        // Frequency first, then content, so the ranking is deterministic across runs and platforms.
        std::vector<std::size_t> ranks(words.size());
        std::iota(ranks.begin(), ranks.end(), (std::size_t)0);
        std::sort(ranks.begin(), ranks.end(), [&](std::size_t left, std::size_t right) {
            if (frequencies[left] != frequencies[right]) return frequencies[left] > frequencies[right];
            return words[left] < words[right];
        });
        std::vector<std::string_view> ranked(words.size());
        for (std::size_t rank = 0; rank != ranks.size(); ++rank) ranked[rank] = words[ranks[rank]];
        words = std::move(ranked);
    }
};

/**
 *  @brief One percent of the post-cutoff @p ranking, taken from the end @p slice names.
 *
 *  Both noisy ends are removed before any slice is taken. The most frequent one percent are
 *  stopwords that every haystack holds, which would measure the reporting path rather than the
 *  automaton; terms occurring once are noise no haystack reaches twice. The top cutoff is a
 *  fraction of @b all distinct terms, hapax included, so the slice stays where it is whenever the
 *  hapax filter moves.
 */
static std::vector<std::string> substrings_vocabulary(substrings_ranking_t const &ranking, substrings_slice_t slice) {
    // ? A corpus without repeated words, such as nucleotides, has no word slice.
    if (ranking.words.empty()) return {};
    std::size_t const dropped = min_of<std::size_t>(
        (std::size_t)((double)ranking.distinct_total * substrings_frequent_cutoff_k), ranking.words.size());
    std::size_t const available = ranking.words.size() - dropped;
    std::size_t const wanted = max_of<std::size_t>(available / 100, 1);
    std::size_t const first = slice == substrings_slice_t::frequent_k ? dropped : dropped + available - wanted;
    return {ranking.words.begin() + first, ranking.words.begin() + first + wanted};
}

/** The needles of @p slice: sampled from @p corpus, or cut from its word @p ranking, which the
 *  first word slice a caller asks for builds and the rest reuse. */
static std::vector<std::string> substrings_needles(environment_t const &env, corpus_t const &corpus,
                                                   std::optional<substrings_ranking_t> &ranking,
                                                   substrings_slice_t slice) {
    if (slice == substrings_slice_t::sampled_k) return substrings_sampled(env, corpus);
    if (!ranking) ranking.emplace(corpus);
    return substrings_vocabulary(*ranking, slice);
}

#pragma endregion Vocabulary

#pragma region Inputs

/** One vocabulary slice, and one replacement per needle for a rewrite to substitute. */
struct substrings_dictionary_t {

    /** The words this dictionary was compiled from. */
    std::vector<std::string> needles;

    /** Every replacement back to back, which CPU arms read and device arms gather a tape from. */
    heap_vector<char> replacement_bytes;

    /** One per needle, alternating with an empty deletion. */
    std::vector<sz_string_view_t> replacement_views;

    sz_case_sensitivity_t sensitivity;

    substrings_dictionary_t(std::vector<std::string> words, sz_case_sensitivity_t sensitivity)
        : needles(std::move(words)), replacement_bytes(heap_allocator_<char>()), replacement_views(needles.size()),
          sensitivity(sensitivity) {
        for (std::size_t index = 0; index != needles.size(); ++index) {
            std::string const replacement = index % 2 ? std::string() : "<" + std::to_string(index) + ">";
            if (failed(replacement_bytes.append({replacement.data(), replacement.size()}))) throw std::bad_alloc();
            replacement_views[index].length = replacement.size();
        }
        // The arena's address is final only once it has stopped growing.
        std::size_t written = 0;
        for (sz_string_view_t &view : replacement_views) {
            view.start = replacement_bytes.data() + written;
            written += view.length;
        }
    }
    sz_strings_view_t needle_strings() const noexcept {
        sz_strings_view_t result {};
        result.layout = sz_strings_accessor_k, result.count = needles.size();
        result.data.accessor.handle = needles.data();
        result.data.accessor.get = [](void const *handle, sz_size_t const *indices, sz_size_t count,
                                      sz_string_view_t *views) {
            auto const *strings = static_cast<std::string const *>(handle);
            for (sz_size_t position = 0; position != count; ++position) {
                std::string const &needle = strings[indices[position]];
                views[position] = {needle.data(), needle.size()};
            }
        };
        return result;
    }
    sz_strings_view_t replacements() const noexcept {
        sz_strings_view_t result {};
        sz_strings_from_string_views(replacement_views.data(), replacement_views.size(), &result);
        return result;
    }
    std::size_t needle_bytes() const noexcept {
        std::size_t total = 0;
        for (std::string const &needle : needles) total += needle.size();
        return total;
    }

    substrings_dictionary_t(substrings_dictionary_t const &) = delete;
    substrings_dictionary_t &operator=(substrings_dictionary_t const &) = delete;
};

/** Compiles @p dictionary under @p policy through @p init, the one kernel a row times. */
template <typename init_type_>
substrings_prepared_t compiled_substrings(substrings_dictionary_t const &dictionary,
                                          sz_substrings_overlap_policy_t policy, init_type_ init,
                                          sz_allocator_t allocator, sz_size_t matches_budget = 0,
                                          sz_size_t haystacks_budget = 0, sz_stream_t stream = nullptr) {
    substrings_prepared_t engine(stream);
    sz_strings_view_t const needles = dictionary.needle_strings();
    if (init(&engine.raw(), &needles, dictionary.sensitivity, policy, STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO,
             matches_budget, haystacks_budget, &allocator, stream) != sz_success_k)
        throw std::runtime_error("The vocabulary would not compile.");
    return engine;
}

/** Host views of the corpus, copied into a resident tape by device benchmarks. */
struct substrings_corpus_t {

    /** One view per haystack, in corpus order. */
    std::vector<sz_string_view_t> views;

    /** Views over the leading @p limit tokens of @p corpus, or over all of them. */
    explicit substrings_corpus_t(corpus_t const &corpus, std::size_t limit = (std::numeric_limits<std::size_t>::max)())
        : views(min_of(corpus.tokens.size(), limit)) {
        for (std::size_t index = 0; index != views.size(); ++index) {
            token_view_t const token = corpus.tokens[index];
            views[index] = {token.data(), token.size()};
        }
    }

    /** Views over @p spans, whose text storage must outlive this corpus. */
    explicit substrings_corpus_t(std::vector<sz_string_view_t> const &spans) : views(spans.size()) {
        for (std::size_t index = 0; index != spans.size(); ++index) views[index] = spans[index];
    }

    sz_strings_view_t haystacks() const noexcept {
        sz_strings_view_t result {};
        sz_strings_from_string_views(views.data(), views.size(), &result);
        return result;
    }

    std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (sz_string_view_t const &view : views) total += view.length;
        return total;
    }

    /** What one round over every haystack reports: its bytes as both throughput and operations. */
    call_result_t round(check_value_t check_value) const {
        std::size_t const total = bytes();
        call_result_t result(total, check_value, total);
        return result;
    }
};

#pragma endregion Inputs

#pragma region Arms

/** The workspace one arm's rounds run in, on the device where it has memory of its own, and the
 *  overflow word they write in pinned memory beside it. */
struct substrings_workspace_t {

    /** Bytes @c sz_substrings_workspace names for the engine over the whole corpus. */
    device_vector<sz_byte_t> block;

    /** Matches a round found past the engine's budget, which every emitting round checks. */
    pinned_vector<sz_size_t> overflow;

    substrings_workspace_t(substrings_prepared_t &engine, substrings_corpus_t const &corpus,
                           std::optional<std::reference_wrapper<device_backend_t const>> runtime) {
        sz_stream_t const stream = runtime ? runtime->get().stream : nullptr;
        bool const separate = runtime && runtime->get().separate();
        sz_workspace_t needed {};
#if STRINGZILLA_HEADER_ONLY
        // A header-only build links no dispatch point.
        sz_unused_(corpus);
        if (sz_substrings_workspace_cpu_(&engine.raw(), engine.raw().capability, &needed, stream) != sz_success_k)
#else
        if (sz_substrings_workspace(&engine.raw(), corpus.views.size(), corpus.bytes(), &needed, stream) !=
            sz_success_k)
#endif
            throw std::runtime_error("The workspace could not be sized.");
        sz_allocator_t const scratch = separate ? runtime->get().device : workspace_policy_(engine.raw().capability);
        block = device_vector<sz_byte_t>(device_policy_allocator<sz_byte_t>(scratch, stream));
        if (block.resize_uninitialized(needed.device.fastest_bytes) != sz::status_t::success_k)
            throw std::runtime_error("The workspace could not be allocated.");
        overflow = filled_vector(
            1, 0,
            policy_allocator<sz_size_t>(separate ? runtime->get().pinned : round_policy_(engine.raw().capability),
                                        stream));
    }

    /** Throws when the round joined on @p capability outran its engine's match budget. */
    void check(sz_capability_t capability, sz_stream_t stream) {
        join_engine(capability, stream);
        if (overflow[0]) throw std::runtime_error("The round outran its match budget.");
    }
};

/** Counts every match in the whole corpus, one call per round, into counts it owns. */
template <typename function_type_>
struct substrings_counts_from_sz {

    /** The compiled vocabulary this arm walks, policy included. */
    substrings_prepared_t &engine;
    function_type_ counts_kernel;

    /** The haystacks one round walks. */
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** @b [haystacks], what a round fills and the host checks. */
    round_output<sz_size_t> counts;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** What every round runs in. */
    substrings_workspace_t workspace;

    substrings_counts_from_sz(function_type_ kernel, substrings_prepared_t &engine, substrings_corpus_t const &corpus,
                              sz_strings_view_t const &haystacks,
                              std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : engine(engine), counts_kernel(kernel), corpus(corpus), haystacks(haystacks),
          counts(corpus.views.size(), round_policy_(engine.raw().capability), runtime),
          stream(runtime ? runtime->get().stream : nullptr), workspace(engine, corpus, runtime) {}

    call_result_t operator()(std::size_t) {
        if (counts_kernel(&engine.raw(), &haystacks, counts.data(), sizeof(sz_size_t), workspace.overflow.data(),
                          workspace.block.data(), workspace.block.size(), stream) != sz_success_k)
            throw std::runtime_error("The counting round failed.");
        check_value_t mixed = 0;
        for (sz_size_t const count : counts.read(engine.raw().capability)) mixed = mixed * 31u + (check_value_t)count;
        workspace.check(engine.raw().capability, stream);
        return corpus.round(mixed);
    }
};

/** Reports every match in the whole corpus, into an array its own backend sized. */
template <typename function_type_>
struct substrings_search_from_sz {

    /** The compiled vocabulary this arm walks, policy included. */
    substrings_prepared_t &engine;
    function_type_ find_kernel;

    /** The haystacks one round walks. */
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** @b [haystacks + 1] boundaries into @c matches. */
    pinned_vector<sz_size_t> offsets;

    /** Sized by a size query, so a round never grows it. */
    pinned_vector<sz_match_t> matches;
    bool sized = false;

    /** What every round runs in. */
    substrings_workspace_t workspace;

    substrings_search_from_sz(function_type_ kernel, substrings_prepared_t &engine, substrings_corpus_t const &corpus,
                              sz_strings_view_t const &haystacks,
                              std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : engine(engine), find_kernel(kernel), corpus(corpus), haystacks(haystacks),
          stream(runtime ? runtime->get().stream : nullptr),
          offsets(filled_vector(corpus.views.size() + 1, {},
                                policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))),
          matches(policy_allocator<sz_match_t>(round_policy_(engine.raw().capability), stream)),
          workspace(engine, corpus, runtime) {}

    /** The size query, a whole walk, run once the filter keeps the row. */
    void preprocess() {
        if (sized) return;
        if (find_kernel(&engine.raw(), &haystacks, nullptr, 0, offsets.data(), workspace.overflow.data(),
                        workspace.block.data(), workspace.block.size(), stream) != sz_success_k)
            throw std::runtime_error("The reporting round could not be sized.");
        workspace.check(engine.raw().capability, stream);
        // The boundaries name the survivors, which a cover thins below what the sizing walk emitted.
        if (failed(matches.resize_uninitialized(offsets[corpus.views.size()]))) throw std::bad_alloc();
        sized = true;
    }

    call_result_t operator()(std::size_t) {
        if (find_kernel(&engine.raw(), &haystacks, matches.data(), matches.size(), offsets.data(),
                        workspace.overflow.data(), workspace.block.data(), workspace.block.size(),
                        stream) != sz_success_k)
            throw std::runtime_error("The reporting round failed.");
        workspace.check(engine.raw().capability, stream);
        return corpus.round((check_value_t)offsets[corpus.views.size()]);
    }
};

/** Rewrites the whole corpus onto one tape its own backend sized. */
template <typename function_type_>
struct substrings_replace_from_sz {

    /** The compiled vocabulary this arm walks, policy included. */
    substrings_prepared_t &engine;
    function_type_ replace_kernel;

    /** The haystacks one round walks. */
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** Borrowed view of the replacements, of the same kind. */
    sz_strings_view_t replacements;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** @b [haystacks + 1] rewritten boundaries, the last the total. */
    pinned_vector<sz_size_t> offsets;

    /** Sized by a size query, so a round never grows it. */
    pinned_vector<char> tape;
    bool sized = false;

    /** What every round runs in. */
    substrings_workspace_t workspace;

    substrings_replace_from_sz(function_type_ kernel, substrings_prepared_t &engine, substrings_corpus_t const &corpus,
                               sz_strings_view_t const &haystacks, sz_strings_view_t const &replacements,
                               std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : engine(engine), replace_kernel(kernel), corpus(corpus), haystacks(haystacks), replacements(replacements),
          stream(runtime ? runtime->get().stream : nullptr),
          offsets(filled_vector(corpus.views.size() + 1, {},
                                policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))),
          tape(policy_allocator<char>(round_policy_(engine.raw().capability), stream)),
          workspace(engine, corpus, runtime) {}

    /** The size query, a whole walk, run once the filter keeps the row. */
    void preprocess() {
        if (sized) return;
        if (replace_kernel(&engine.raw(), &haystacks, &replacements, nullptr, 0, offsets.data(),
                           workspace.overflow.data(), workspace.block.data(), workspace.block.size(),
                           stream) != sz_success_k)
            throw std::runtime_error("The rewriting round could not be sized.");
        workspace.check(engine.raw().capability, stream);
        if (failed(tape.resize_uninitialized(offsets[corpus.views.size()]))) throw std::bad_alloc();
        sized = true;
    }

    call_result_t operator()(std::size_t) {
        if (replace_kernel(&engine.raw(), &haystacks, &replacements, tape.data(), tape.size(), offsets.data(),
                           workspace.overflow.data(), workspace.block.data(), workspace.block.size(),
                           stream) != sz_success_k)
            throw std::runtime_error("The rewriting round failed.");
        workspace.check(engine.raw().capability, stream);
        return corpus.round((check_value_t)offsets[corpus.views.size()]);
    }
};

/** Scores every haystack against the whole vocabulary as one BM25 query, into scores it owns. */
template <typename function_type_>
struct substrings_bm25_from_sz {

    /** The compiled vocabulary, which is the query. */
    substrings_prepared_t &engine;
    function_type_ scores_kernel;

    /** The haystacks one round scores. */
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** The customary @c k1 and @c b, over the corpus's mean bytes. */
    sz_substrings_bm25_t parameters;

    /** @b [needles], all one: a weight scales a term, not the walk. */
    pinned_vector<sz_f32_t> weights;

    /** @b [haystacks], what a round fills, on a device with memory of its own. */
    device_vector<sz_f32_t> device_scores;

    /** @b [haystacks], what the host checks. */
    pinned_vector<sz_f32_t> scores;
    std::optional<std::reference_wrapper<device_backend_t const>> runtime;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** What every round runs in. */
    substrings_workspace_t workspace;

    substrings_bm25_from_sz(function_type_ kernel, substrings_prepared_t &engine, substrings_corpus_t const &corpus,
                            sz_strings_view_t const &haystacks,
                            std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : engine(engine), scores_kernel(kernel), corpus(corpus), haystacks(haystacks), parameters {1.2f, 0.75f, 0},
          weights(filled_vector(engine.raw().needles_count, 1.0f,
                                policy_allocator<sz_f32_t>(round_policy_(engine.raw().capability),
                                                           runtime ? runtime->get().stream : nullptr))),
          runtime(runtime), stream(runtime ? runtime->get().stream : nullptr), workspace(engine, corpus, runtime) {
        std::size_t const bytes = corpus.bytes();
        parameters.average_document_length = (sz_f32_t)bytes / (sz_f32_t)max_of<std::size_t>(corpus.views.size(), 1);
        bool const separate = runtime && runtime->get().separate();
        scores = filled_vector(corpus.views.size(), 0.0f,
                               policy_allocator<sz_f32_t>(
                                   separate ? runtime->get().pinned : round_policy_(engine.raw().capability), stream));
        if (!separate) return;
        device_scores = device_vector<sz_f32_t>(device_policy_allocator<sz_f32_t>(runtime->get().device, stream));
        if (device_scores.resize_uninitialized(corpus.views.size()) != sz::status_t::success_k)
            throw std::runtime_error("The device would not hold the scores.");
    }

    call_result_t operator()(std::size_t) {
        if (scores_kernel(&engine.raw(), &haystacks, nullptr, &parameters, weights.data(),
                          device_scores.size() == 0 ? scores.data() : device_scores.data(), sizeof(sz_f32_t),
                          workspace.block.data(), workspace.block.size(), stream) != sz_success_k)
            throw std::runtime_error("The scoring round failed.");
        if (device_scores.size() != 0 &&
            copy_device_to_host(device_scores, std::span<sz_f32_t>(scores), runtime->get()) != sz_success_k)
            throw std::runtime_error("The scores would not come back.");
        join_engine(engine.raw().capability, stream);
        // Backends round their sums differently, so the check is which haystacks scored rather than how much.
        check_value_t scored = 0;
        for (sz_f32_t const score : scores) scored += score > 0;
        return corpus.round(scored);
    }
};

#pragma endregion Arms

} // namespace ashvardanian::stringzilla::bench
