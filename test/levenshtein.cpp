/**
 *  @file test/levenshtein.cpp
 *  @author Ash Vardanian
 *  @date September 6, 2023
 *  @brief Levenshtein edit-distance tests: known answers, a textbook DP oracle, and the dispatched
 *      entry points against it.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#undef STRINGZILLA_DEBUG
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

/*  Make sure to include the StringZilla headers before anything else, to intercept missing
 *  `#include` directives and other issues. */
#include "stringzilla/stringzilla.h"   // `sz_levenshtein_engine_init`, `sz_levenshtein_engine_t`
#include "stringzilla/stringzilla.hpp" // `sz::default_capabilities`

#include "cross.hpp"   // `levenshtein_backend_t`, `check_levenshtein_unit_`, `check_levenshtein_equivalence_`
#include "harness.hpp" // `case_stream_key`

namespace ashvardanian::stringzilla::test {

#pragma region Helpers

/** The dispatched engine builder over the CPU capabilities, in the shape of its capability kernels,
 *  whose mask sits before the allocator. */
static sz_status_t levenshtein_engine_init_dispatched_(sz_levenshtein_engine_t *engine,
                                                       sz_strings_view_t const *queries, sz_levenshtein_symbol_t symbol,
                                                       sz_allocator_t *allocator, sz_stream_t stream) {
    return sz_levenshtein_engine_init(engine, queries, symbol, sz::default_capabilities(), allocator, stream);
}

/** The dispatched builder and the verb that scores whatever capability it prepared for. */
static levenshtein_backend_t const levenshtein_dispatched {
    "dispatched", levenshtein_engine_init_dispatched_, sz_levenshtein_distances, sz_levenshtein_distances_workspace};

#pragma endregion Helpers

/** Known answers: the classic pairs, empties on either side, identity, the 64-symbol word boundary,
 *  and multi-byte runes, through the dispatched entry points. */
void test_levenshtein_unit() {
    expect_equal(sz_levenshtein_query_words(STRINGZILLA_SIZE_MAX), STRINGZILLA_SIZE_MAX / 64 + 1);
    check_levenshtein_unit_(levenshtein_dispatched);
}

/** Degenerate inputs for the edit-distance family, asserting survival and the stated refusals.
 *  Answers are not the subject here: empties are accepted, a refused allocation is reported, and no
 *  failure writes an output. */
void test_levenshtein_safety() { check_levenshtein_safety_(levenshtein_dispatched); }

/** Drives the oracle sweeps and the serial-versus-dispatched differential. */
void test_levenshtein_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_levenshtein_equivalence_(generator, levenshtein_dispatched);
}

} // namespace ashvardanian::stringzilla::test
