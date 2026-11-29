/**
 *  @file test/utf8_graphemes.cpp
 *  @author Ash Vardanian
 *  @date June 22, 2026
 *  @brief UAX-29 grapheme-cluster (Grapheme_Cluster_Break) tests: known-answer goldens,
 *      malformed-input safety, and the serial-vs-dispatched differential over hardened corpora.
 *
 *  No rule transcription checks the serial kernel here: @c test/utf8_graphemes.py holds every
 *  capability to each boundary of Unicode's own GraphemeBreakTest.txt, at the tables' version.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(STRINGZILLA_DEBUG)
#undef STRINGZILLA_DEBUG
#endif
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

#include <stringzilla/stringzilla.hpp> // `sz::string_view_t`

#include <string> // `std::string`
#include <vector> // `std::vector`

#include "cross.hpp" // `check_utf8_graphemes_unit_` and the shared segmentation harness

namespace ashvardanian::stringzilla::test {

/** The grapheme-cluster dispatch point in the shape of a segmentation backend. */
static utf8_segment_backend_t const utf8_graphemes_dispatched = {"dispatched", cpu_best<sz_utf8_graphemes_best>};

#pragma region Unit

/** Known-answer grapheme-cluster vectors via the dispatch point and the C++ range. */
void test_utf8_graphemes_unit() {
    check_utf8_graphemes_unit_(utf8_graphemes_dispatched);

    // C++ range wrapper known-answer: the view must faithfully expose the kernel's clusters.
    std::vector<std::string> const clusters =
        sz::utf8_graphemes(sz::string_view_t("ab")).template to<std::vector<std::string>>();
    expect_true(clusters.size() == 2 && clusters[0] == "a" && clusters[1] == "b", "C++ utf8_graphemes range");

    // Grapheme-cluster counts for the shared prose fixtures; per-fixture rationale lives in test/utf8.hpp.
    auto count_graphemes = [](std::string_view text) {
        return sz::utf8_graphemes(sz::string_view_t(text)).template to<std::vector<std::string>>().size();
    };
    expect_equal(count_graphemes(utf8_prose_pride_caption()), 206, "pride_caption graphemes");
    expect_equal(count_graphemes(utf8_prose_devanagari_tip()), 252, "devanagari_tip graphemes");
    expect_equal(count_graphemes(utf8_prose_concert_post()), 134, "concert_post graphemes");
    expect_equal(count_graphemes(utf8_prose_rtl_scripts()), 256, "rtl_scripts graphemes");
    expect_equal(count_graphemes(utf8_prose_micro_prepend()), 3, "micro_prepend graphemes");

    // Codepoints are not clusters: the emoji paragraph has more runes than grapheme clusters.
    std::size_t const pride_caption_runes =
        sz::utf8_runes(sz::string_view_t(utf8_prose_pride_caption())).template to<std::vector<sz_rune_t>>().size();
    expect_equal(pride_caption_runes, 222, "pride_caption runes");
    expect_true(pride_caption_runes > count_graphemes(utf8_prose_pride_caption()),
                "pride_caption runes exceed graphemes");
}

#pragma endregion Unit

#pragma region Rule coverage

/** Rule-coverage gate: every GB motif agrees serial-vs-dispatched at window phases. */
void test_utf8_graphemes_rules() { check_utf8_graphemes_rules_(utf8_graphemes_dispatched); }

#pragma endregion Rule coverage

#pragma region Safety

/** Malformed-input safety of the grapheme-cluster dispatch point. */
void test_utf8_graphemes_safety() {
    split_mix_generator_t generator {case_stream_key()};
    check_utf8_graphemes_safety_(generator, utf8_graphemes_dispatched);
}

#pragma endregion Safety

#pragma region Drivers

/** Serial-vs-dispatched grapheme differential over the dense and long-range corpora. */
void test_utf8_graphemes_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_utf8_graphemes_equivalence_(generator, utf8_graphemes_dispatched);
}

#pragma endregion Drivers

} // namespace ashvardanian::stringzilla::test
