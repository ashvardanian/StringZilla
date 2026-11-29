/**
 *  @file test/utf8_wordbreaks.cpp
 *  @author Ash Vardanian
 *  @date June 22, 2026
 *  @brief UAX-29 word-boundary (Word_Break) tests: known-answer goldens, malformed-input safety,
 *      and the serial-vs-dispatched differential over hardened corpora.
 *
 *  No rule transcription checks the serial kernel here: @c test/utf8_wordbreaks.py holds every
 *  capability to each boundary of Unicode's own WordBreakTest.txt, at the tables' version.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#undef STRINGZILLA_DEBUG
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

#include <stringzilla/stringzilla.hpp> // `sz::string_view_t`

#include <string> // `std::string`
#include <vector> // `std::vector`

#include "cross.hpp" // `check_utf8_wordbreaks_unit_` and the shared segmentation harness

namespace ashvardanian::stringzilla::test {

/** The word-break dispatch point in the shape of a segmentation backend. */
static utf8_segment_backend_t const utf8_wordbreaks_dispatched = {"dispatched", cpu_best<sz_utf8_wordbreaks_best>};

#pragma region Unit

/** Whether @p rune between two Latin letters keeps them one UAX-29 word, as word characters do. */
static bool joins_letters_(sz_rune_t rune) {
    char text[6] = {'a'};
    sz_size_t const length = 1 + (sz_size_t)sz_rune_encode(rune, (sz_u8_t *)text + 1);
    text[length] = 'a';
    sz_size_t lengths[3], count = 0;
    expect_equal(utf8_wordbreaks_dispatched.finder(text, length + 1, lengths, 3, &count, nullptr), sz_success_k);
    return count == 1;
}

/** Known answers on which runes form words, read from the dispatched segmenter. */
static void check_utf8_wordbreaks_classification_() {
    // ASCII letters, digits, underscore, and the mid-word apostrophe are word characters.
    expect_true(joins_letters_('A'));
    expect_true(joins_letters_('z'));
    expect_true(joins_letters_('0'));
    expect_true(joins_letters_('9'));
    expect_true(joins_letters_('_'));
    expect_true(joins_letters_('\''));

    // ASCII whitespace and punctuation are boundaries.
    expect_true(!joins_letters_(' '));
    expect_true(!joins_letters_('\n'));
    expect_true(!joins_letters_('\t'));
    expect_true(!joins_letters_('!'));
    expect_true(!joins_letters_('-'));

    // Latin Extended, Greek, Cyrillic, Hebrew, Arabic letters and Hangul syllables are word characters.
    expect_true(joins_letters_(0x00DF)); // ß
    expect_true(joins_letters_(0x0100)); // Latin Extended-A start
    expect_true(joins_letters_(0x03B1)); // Greek alpha
    expect_true(joins_letters_(0x0430)); // Cyrillic a
    expect_true(joins_letters_(0x05D0)); // Hebrew alef
    expect_true(joins_letters_(0x0627)); // Arabic alef
    expect_true(joins_letters_(0xAC00)); // Hangul first
    expect_true(joins_letters_(0xD7A3)); // Hangul last

    // CJK ideographs, spaces, dashes, and emoji are boundaries (not word characters under TR29).
    expect_true(!joins_letters_(0x4E00));  // CJK first
    expect_true(!joins_letters_(0x9FFF));  // CJK last
    expect_true(!joins_letters_(0x3000));  // Ideographic space
    expect_true(!joins_letters_(0x2014));  // Em dash
    expect_true(!joins_letters_(0x1F600)); // emoji

    // Edge cases.
    expect_true(!joins_letters_(0x0000)); // NUL
    expect_true(!joins_letters_(0x007F)); // DEL
    expect_true(!joins_letters_(0xFFFF)); // BMP max
}

/** Known-answer word-break vectors via the dispatch point and the C++ range. */
void test_utf8_wordbreaks_unit() {
    check_utf8_wordbreaks_classification_();
    check_utf8_wordbreaks_unit_(utf8_wordbreaks_dispatched);

    // C++ range wrapper known-answer: `utf8_wordbreaks()` faithfully tiles the input into the UAX-29 segments
    // (words and the separators between them); concatenating them reconstructs the input.
    {
        sz::string_view_t const text("Hello, world!");
        auto segments = sz::utf8_wordbreaks(text).template to<std::vector<std::string>>();
        expect_true(segments.size() == 5 && segments[0] == "Hello" && segments[3] == "world", "C++ utf8_wordbreaks");
        std::string rejoined;
        for (auto const &s : segments) rejoined += s;
        expect_equal(rejoined, "Hello, world!", "wordbreaks tile losslessly");
    }

    // Word-break counts for the shared prose fixtures; per-fixture rationale lives in test/utf8.hpp.
    auto count_wordbreaks = [](std::string_view text) {
        return sz::utf8_wordbreaks(sz::string_view_t(text)).template to<std::vector<std::string>>().size();
    };
    expect_equal(count_wordbreaks(utf8_prose_hotel_review()), 100, "hotel_review wordbreaks");
    expect_equal(count_wordbreaks(utf8_prose_news_lede()), 83, "news_lede wordbreaks");
    expect_equal(count_wordbreaks(utf8_prose_concert_post()), 69, "concert_post wordbreaks");
    expect_equal(count_wordbreaks(utf8_prose_rtl_scripts()), 98, "rtl_scripts wordbreaks");
    expect_equal(count_wordbreaks(utf8_prose_micro_apostrophe()), 5, "micro_apostrophe wordbreaks");
}

#pragma endregion Unit

#pragma region Rule coverage

/** Rule-coverage gate: every WB motif agrees serial-vs-dispatched at window phases. */
void test_utf8_wordbreaks_rules() { check_utf8_wordbreaks_rules_(utf8_wordbreaks_dispatched); }

#pragma endregion Rule coverage

#pragma region Safety

/** Malformed-input safety of the word-break dispatch point. */
void test_utf8_wordbreaks_safety() {
    split_mix_generator_t generator {case_stream_key()};
    check_utf8_wordbreaks_safety_(generator, utf8_wordbreaks_dispatched);
}

#pragma endregion Safety

#pragma region Drivers

/** Serial-vs-dispatched word differential over the dense, long-range and seam corpora. */
void test_utf8_wordbreaks_all() {
    split_mix_generator_t generator {case_stream_key()};
    check_utf8_wordbreaks_equivalence_(generator, utf8_wordbreaks_dispatched);
}

#pragma endregion Drivers

} // namespace ashvardanian::stringzilla::test
