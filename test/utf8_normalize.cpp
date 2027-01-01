/**
 *  @file test/utf8_normalize.cpp
 *  @author Ash Vardanian
 *  @date June 15, 2026
 *  @brief UTF-8 normalization (NFC/NFD/NFKC/NFKD) known-answer, differential and safety tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(STRINGZILLA_DEBUG)
#undef STRINGZILLA_DEBUG
#endif
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

/*  Make sure to include the StringZilla headers before anything else, to intercept missing
 *  `#include` directives and other issues. */
#include "stringzilla/stringzilla.h"   // `sz_utf8_normalize_best`, `sz_utf8_find_denormalized_best`
#include "stringzilla/stringzilla.hpp" // `sz::utf8_normalize`, `sz::is_normalized`

#include "cross.hpp" // `check_utf8_normalize_unit_`, `check_utf8_normalize_equivalence_`, `check_utf8_normalize_safety_`

namespace ashvardanian::stringzilla::test {

/** The normalization dispatch points, in the shape of one backend's kernels. */
static utf8_normalize_kernels_t const utf8_normalize_dispatched {cpu_best<sz_utf8_normalize_best>,
                                                                 cpu_best<sz_utf8_find_denormalized_best>};

/**
 *  @brief Known-answer unit tests for UTF-8 normalization on simple, hand-verifiable inputs.
 *
 *  Exercises the normalizer and the normalization-violation finder through the dispatch points, and
 *  through the C++ @c sz::string_t and @c sz::string_view_t wrappers @c utf8_normalize,
 *  @c is_normalized and @c utf8_find_denormalized, so a regression that the serial-vs-SIMD
 *  agreement tests would miss - because both share a wrong constant - is still caught against an
 *  external ground truth.
 */
void test_utf8_normalize_unit() {
    check_utf8_normalize_unit_(utf8_normalize_dispatched);

    // C++ binding round-trip: NFC → NFD → NFC should recover the original NFC string.
    char const cafe_nfc[] = "caf\xC3\xA9"; // U+00E9 (precomposed é), 5 bytes
    sz::string_t nfc_str;
    expect_true(sz::succeeded(nfc_str.assign(cafe_nfc)));
    expect_true(sz::succeeded(sz::utf8_normalize(nfc_str, sz_normal_form_nfd_k)));
    expect_true(sz::succeeded(sz::utf8_normalize(nfc_str, sz_normal_form_nfc_k)));
    expect_equal(nfc_str, cafe_nfc);

    // is_normalized: NFC string is normalized under NFC, not NFD (é decomposes in NFD).
    sz::string_view_t nfc_view {cafe_nfc};
    expect_true(sz::is_normalized(nfc_view, sz_normal_form_nfc_k));
    expect_true(!sz::is_normalized(nfc_view, sz_normal_form_nfd_k));

    // is_normalized on the owning type mirrors the view behaviour.
    sz::string_t nfc_own;
    expect_true(sz::succeeded(nfc_own.assign(cafe_nfc)));
    expect_true(sz::is_normalized(nfc_own, sz_normal_form_nfc_k));
    expect_true(!sz::is_normalized(nfc_own, sz_normal_form_nfd_k));

    // utf8_find_denormalized finds an offset in a non-normalized string.
    expect_true(sz::utf8_find_denormalized(nfc_view, sz_normal_form_nfd_k) != sz::string_view_t::npos);
    expect_true(sz::utf8_find_denormalized(nfc_own, sz_normal_form_nfd_k) != sz::string_t::npos);

    // NFKD of "ﬁ" (U+FB01 LATIN SMALL LIGATURE FI) decomposes to "fi".
    char const ligature_fi[] = "\xEF\xAC\x81"; // U+FB01
    sz::string_t fi_str;
    expect_true(sz::succeeded(fi_str.assign(ligature_fi)));
    expect_true(sz::succeeded(sz::utf8_normalize(fi_str, sz_normal_form_nfkd_k)));
    expect_true(sz::contains(fi_str, 'f'));
    expect_true(sz::contains(fi_str, 'i'));
}

/** Each scalar value alone fits @c sz_utf8_normalize_target_capacity in every form;
 *  one reaches it. */
static void check_utf8_normalize_capacity_() {
    for (sz_normal_form_t const form : normal_forms_) {
        sz_size_t const growth = form == sz_normal_form_nfd_k || form == sz_normal_form_nfc_k ? 3 : 11;
        sz_size_t const limit = STRINGZILLA_SIZE_MAX / growth;
        expect_equal(sz_utf8_normalize_target_capacity(limit, form), limit * growth);
        expect_equal(sz_utf8_normalize_target_capacity(limit + 1, form), STRINGZILLA_SIZE_MAX);

        bool reached = false;
        for (sz_rune_t rune = 0; rune <= 0x10FFFF; ++rune) {
            if (rune >= 0xD800 && rune <= 0xDFFF) continue;
            char source[4], target[64];
            sz_size_t const length = (sz_size_t)sz_rune_encode(rune, (sz_u8_t *)source);
            sz_size_t const capacity = length * growth;
            expect_equal(sz_utf8_normalize_target_capacity(length, form), capacity);
            std::fill_n(target, sizeof(target), char(0x5A));
            sz_size_t const written = kernel_result<sz_size_t>(utf8_normalize_dispatched.normalize, source, length,
                                                               form, target);
            expect_true(written <= capacity, "A codepoint outgrew the per-form normalization bound");
            expect_true(std::all_of(target + capacity, target + sizeof(target), [](char byte) { return byte == 0x5A; }),
                        "A codepoint wrote past the per-form normalization bound");
            reached = reached || written == capacity;
        }
        expect_true(reached, "No codepoint reaches the per-form normalization bound");
    }
}

/** Malformed inputs and the capacity of every scalar value, through the dispatch points. */
void test_utf8_normalize_safety() {
    check_utf8_normalize_capacity_();
    split_mix_generator_t generator {case_stream_key()};
    check_utf8_normalize_safety_(generator, utf8_normalize_dispatched);
}

/** The normalization differential fuzz of the dispatch points against the serial kernels. */
void test_utf8_normalize_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_utf8_normalize_equivalence_(generator, utf8_normalize_dispatched);
}

} // namespace ashvardanian::stringzilla::test
