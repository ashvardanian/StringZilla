/**
 *  @file test/subdocuments.cpp
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Path query tests: RFC 9535 and XPath known answers, malformed documents and paths, and
 *      the dispatched verbs checked against the serial ones.
 *
 *  The checks live in `cross.hpp`, where every CPU tier runs them by name; this file runs them over
 *  the dispatch points, plus what only a library build compiles: patterns the regex family refuses.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(STRINGZILLA_DEBUG)
#undef STRINGZILLA_DEBUG
#endif
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

#include <string> // `std::string`
#include <vector> // `std::vector`

#include "stringzilla/stringzilla.h"   // `sz_subdocuments_counts`, `sz_subdocuments_engine_t`
#include "stringzilla/stringzilla.hpp" // `sz::default_capabilities`

#include "cross.hpp"   // `subdocuments_tier_t`, `check_subdocuments_unit_`, `check_subdocuments_safety_`
#include "harness.hpp" // `case_stream_key`, `expect_true`

namespace ashvardanian::stringzilla::test {

#pragma region Helpers

/** The dispatched engine builder over the CPU capabilities, in the shape of its capability kernels,
 *  whose mask sits before the allocator. */
static sz_status_t subdocuments_engine_init_dispatched_(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *paths, sz_subdocuments_format_t format,
                                                        sz_subdocuments_options_t options, sz_size_t *malformed_index,
                                                        sz_allocator_t *allocator, sz_stream_t stream) {
    return sz_subdocuments_engine_init(engine, paths, format, options, malformed_index, sz::default_capabilities(),
                                       allocator, stream);
}

/** The dispatched builder and the verbs that walk whatever capability it compiled for. */
static subdocuments_tier_t const subdocuments_dispatched {subdocuments_engine_init_dispatched_,
                                                          sz_subdocuments_workspace, sz_subdocuments_counts,
                                                          sz_subdocuments_find, sz_subdocuments_contains};

#pragma endregion Helpers

#pragma region Unit Cases

/** RFC 9535's bookstore and examples, XPath over an XML bookstore, refused paths and capacities. */
void test_subdocuments_unit() {
    check_subdocuments_unit_(subdocuments_dispatched);

    // Containment marks the documents counts finds a node in, past one block of 64 and into a
    // partial last byte, whose bits past the last document stay zero; `{}` stands in for an empty
    // document, which is malformed.
    {
        std::vector<std::string> documents(70, R"({"b": [1, 2]})");
        for (std::size_t index = 0; index < documents.size(); index += 3) documents[index] = R"({"a": {"c": 3}})";
        documents[5] = "{}";
        std::vector<std::string> const paths {"$.a.c", "$.d"};
        std::vector<sz_string_view_t> document_views;
        sz_strings_view_t const document_strings = strings_over_(documents, document_views);
        sz_subdocuments_engine_t engine;
        sz_size_t malformed_index = 0;
        expect_equal(subdocuments_compile_(subdocuments_dispatched, &engine, paths, sz_subdocuments_json_k,
                                           &malformed_index, nullptr),
                     sz_success_k);
        std::vector<sz_size_t> counts(documents.size());
        std::vector<sz_u1x8_t> contained(sz_size_divide_round_up(documents.size(), 8), 0xFF);
        subdocuments_workspace_t workspace(sz_subdocuments_workspace, &engine, &document_strings);
        expect_equal(sz_subdocuments_counts(&engine, &document_strings, counts.data(), sizeof(sz_size_t),
                                            &workspace.malformed_index, &workspace.overflow, workspace.data(),
                                            workspace.bytes, nullptr),
                     sz_success_k);
        expect_equal(sz_subdocuments_contains(&engine, &document_strings, contained.data(), &workspace.malformed_index,
                                              &workspace.overflow, workspace.data(), workspace.bytes, nullptr),
                     sz_success_k);
        expect_equal(workspace.malformed_index, documents.size());
        for (std::size_t index = 0; index != documents.size(); ++index)
            expect_equal((contained[index >> 3] >> (index & 7) & 1) != 0, counts[index] != 0);
        expect_equal(contained.back() >> (documents.size() & 7), 0);

        // The walk stops at its first match, so a document broken past it is marked, not refused.
        std::vector<std::string> const broken {R"({"a": {"c": 3}, )"};
        std::vector<sz_string_view_t> broken_views;
        sz_strings_view_t const broken_strings = strings_over_(broken, broken_views);
        sz_u1x8_t broken_contained = 0;
        expect_equal(sz_subdocuments_contains(&engine, &broken_strings, &broken_contained, &workspace.malformed_index,
                                              &workspace.overflow, workspace.data(), workspace.bytes, nullptr),
                     sz_success_k);
        expect_equal(broken_contained, 1);
        expect_equal(sz_subdocuments_counts(&engine, &broken_strings, counts.data(), sizeof(sz_size_t),
                                            &workspace.malformed_index, &workspace.overflow, workspace.data(),
                                            workspace.bytes, nullptr),
                     sz_invalid_syntax_k);
        expect_equal(workspace.malformed_index, 0);
        sz_subdocuments_engine_free(&engine, nullptr);
    }

    // RFC 8259 leaves repeated names open: by default each repeat is entered, under the option
    // only the first, while a wildcard enters every member either way.
    {
        std::vector<std::string> const documents {R"({"a":1,"a":2,"b":{"a":3,"a":4}})"};
        std::vector<sz_string_view_t> document_views;
        sz_strings_view_t const document_strings = strings_over_(documents, document_views);
        struct duplicate_case_t {
            char const *path;
            sz_size_t repeated, first;
        };
        for (duplicate_case_t const expected :
             {duplicate_case_t {"$.a", 2, 1}, duplicate_case_t {"$.b.a", 2, 1}, duplicate_case_t {"$.*", 3, 3}}) {
            for (sz_subdocuments_options_t const options :
                 {sz_subdocuments_options_none_k, sz_subdocuments_duplicate_names_first_k}) {
                std::vector<std::string> const paths {expected.path};
                std::vector<sz_string_view_t> path_views;
                sz_strings_view_t const path_strings = strings_over_(paths, path_views);
                sz_subdocuments_engine_t engine;
                sz_size_t malformed_index = 0, count = 0;
                expect_equal(
                    sz_subdocuments_engine_init(&engine, &path_strings, sz_subdocuments_json_k, options,
                                                &malformed_index, sz::default_capabilities(), nullptr, nullptr),
                    sz_success_k);
                subdocuments_workspace_t workspace(sz_subdocuments_workspace, &engine, &document_strings);
                expect_equal(sz_subdocuments_counts(&engine, &document_strings, &count, sizeof(sz_size_t),
                                                    &workspace.malformed_index, &workspace.overflow, workspace.data(),
                                                    workspace.bytes, nullptr),
                             sz_success_k);
                expect_equal(count, options == sz_subdocuments_options_none_k ? expected.repeated : expected.first);
                sz_subdocuments_engine_free(&engine, nullptr);
            }
        }
    }

    // A bare filter tests the root itself, beside an ordinary path in the same vocabulary.
    {
        sz_subdocuments_engine_t engine;
        sz_size_t malformed_index = 0;
        expect_equal(subdocuments_compile_(subdocuments_dispatched, &engine, {"?@.a > 2", "$.c"},
                                           sz_subdocuments_json_k, &malformed_index, nullptr),
                     sz_success_k);
        subdocuments_found_t const found = subdocuments_find_(
            subdocuments_dispatched, &engine, {R"({"a":1,"b":2})", R"({"a":5})", R"({"c":3})", "[1,2]"});
        if (!expect_equal(found.status, sz_success_k) ||
            !expect_equal(found.offsets, std::vector<sz_size_t>({0, 0, 1, 2, 2})))
            return;
        expect_true(found.matches[0].haystack_index == 1 && found.matches[0].needle_index == 0);
        expect_true(found.matches[0].byte_offset == 0 && found.matches[0].byte_length == 7);
        expect_true(found.matches[1].haystack_index == 2 && found.matches[1].needle_index == 1);
        expect_true(found.matches[1].byte_offset == 5 && found.matches[1].byte_length == 1);
        sz_subdocuments_engine_free(&engine, nullptr);
        expect_equal(subdocuments_compile_status_(subdocuments_dispatched, {"?@.a,", "$.a"}, sz_subdocuments_json_k,
                                                  malformed_index),
                     sz_invalid_syntax_k);
        expect_equal(malformed_index, 0);
    }
}

/** What the verbs refuse, which is as much of the contract as what they accept. */
void test_subdocuments_safety() {
    check_subdocuments_safety_(subdocuments_dispatched);

    // A pattern the regex family refuses refuses the path spelling it, whichever filter holds it.
    sz_size_t malformed_index = 0;
    expect_equal(
        subdocuments_compile_status_(subdocuments_dispatched, {"$.a", "$[?@.b]", "$[?@.c || match(@.a, 'x[')]"},
                                     sz_subdocuments_json_k, malformed_index),
        sz_invalid_syntax_k);
    expect_equal(malformed_index, 2);

    sz_subdocuments_engine_t filter {};
    if (expect_equal(subdocuments_compile_(subdocuments_dispatched, &filter, {"$[?search(@, 'a(?=b)')]"},
                                           sz_subdocuments_json_k, &malformed_index, nullptr),
                     sz_success_k)) {
        sz_workspace_t needed {};
        expect_equal(sz_subdocuments_workspace(&filter, 1, STRINGZILLA_SIZE_MAX / sizeof(sz_u64_t), &needed, nullptr),
                     sz_unexpected_dimensions_k);
        sz_string_view_t const oversized {"", STRINGZILLA_SIZE_MAX};
        sz_strings_view_t documents {};
        sz_strings_from_string_views(&oversized, 1, &documents);
        alignas(sz_default_alignment_k) sz_byte_t scratch[sz_default_alignment_k] {};
        sz_size_t count = 7, overflow = 9;
        expect_equal(sz_subdocuments_counts(&filter, &documents, &count, sizeof(count), &malformed_index, &overflow,
                                            scratch, STRINGZILLA_SIZE_MAX, nullptr),
                     sz_unexpected_dimensions_k);
        expect_true(count == 7 && overflow == 9);
        sz_subdocuments_engine_free(&filter, nullptr);
    }

    // An arena past 4 GiB never comes back short: a 32-bit build refuses it before allocating, and
    // a 64-bit one asks the allocator for all of it, here one that refuses everything.
    std::string deep_path = "$";
    for (std::size_t step = 0; step != 64; ++step) deep_path += ".a";
    sized_heap_t refusing;
    refusing.growths_left = 0;
    sz_subdocuments_engine_t engine;
    expect_equal(subdocuments_compile_(subdocuments_dispatched, &engine, std::vector<std::string>(10000, deep_path),
                                       sz_subdocuments_json_k, &malformed_index, &refusing.allocator),
                 sizeof(sz_size_t) < sizeof(sz_u64_t) ? sz_overflow_risk_k : sz_bad_alloc_k);
}

/** Random paths over random documents through the dispatched verbs, against the serial ones. */
void test_subdocuments_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_subdocuments_equivalence_(generator, subdocuments_dispatched);
}

#pragma endregion Unit Cases

} // namespace ashvardanian::stringzilla::test
