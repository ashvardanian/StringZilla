"""UTF-8 normalization: sz.utf8_normalize, sz.utf8_find_denormalized and Strings.normalize across the NFC, NFD,
NFKC, NFKD and NFKC_Casefold forms.

Mirrors the C++ test/utf8_normalize.cpp translation unit.

Covers: NFC/NFD/NFKC/NFKD/NFKC_Casefold normalization and denormalization-violation offsets on String and
bytes input, ligature and combining-mark expansions, case folding and dropped default ignorables,
idempotence, whole collections normalized in one call, and cross-backend agreement over
precomposed/decomposed text, malformed UTF-8, and random ASCII corpora.
Baselines: CPython's unicodedata.normalize, including an exhaustive sweep of the algorithmic
Hangul syllable block and a rebuild of toNFKC_Casefold, ICU's Normalizer2 for an exhaustive
all-codepoints sweep and random multi-codepoint sequences, the official UCD NormalizationTest.txt
vectors, a canonical-combining-class ordering invariant checked directly against the CCC table, and
cross-backend self-consistency.

Run:
    uv pip install numpy pyarrow pytest pytest-repeat PyICU
    uv pip install -e . --force-reinstall --no-build-isolation
    uv run --no-project python -m pytest test/utf8_normalize.py -q
    STRINGZILLA_SEED=42 STRINGZILLA_SCALE=10 uv run --no-project python -m pytest test/utf8_normalize.py -q

File: test/utf8_normalize.py
Author: Ash Vardanian
Date: June 15, 2026
"""

import unicodedata
from random import Random

import pytest
from base import (
    assert_backends_agree,
    enabled_gpus,
    get_random_string,
    malformed_utf8_corpus,
    scaled_iterations,
    vector_width_bracketing_strings,
)
from utf8_helpers import combining_scrambles, icu_normalizer

import stringzilla as sz

# region Unit


def test_utf8_normalize_matches_unicodedata():
    """Normalizes ASCII unchanged, converts precomposed/decomposed café and ligatures like `ﬁ` between
    NFC/NFD/NFKC/NFKD, and is idempotent under repeated application.
    Matches `unicodedata.normalize` across several accented and ligature samples for every form."""

    # ASCII is unchanged by all forms
    for form in ("NFC", "NFD", "NFKC", "NFKD"):
        assert sz.utf8_normalize("hello", form) == b"hello"
        assert sz.utf8_normalize("", form) == b""

    # NFC vs NFD differ for precomposed characters
    # "café" with precomposed é (U+00E9)
    cafe_nfc = "café"
    cafe_nfd = "café"  # e + combining acute accent
    # NFC of precomposed → precomposed bytes
    assert sz.utf8_normalize(cafe_nfc, "NFC") == cafe_nfc.encode("utf-8")
    # NFD of precomposed → decomposed bytes
    assert sz.utf8_normalize(cafe_nfc, "NFD") == cafe_nfd.encode("utf-8")
    # NFC of decomposed → precomposed bytes (composition)
    assert sz.utf8_normalize(cafe_nfd, "NFC") == cafe_nfc.encode("utf-8")

    # NFKD of fi ligature (U+FB01) decomposes to "fi"
    assert sz.utf8_normalize("ﬁ", "NFKD") == b"fi"
    assert sz.utf8_normalize("ﬁ", "NFKC") == b"fi"

    # Idempotence: normalizing an already-normalized string gives the same result
    for form in ("NFC", "NFD", "NFKC", "NFKD"):
        once = sz.utf8_normalize("café", form)
        twice = sz.utf8_normalize(once, form)
        assert once == twice, f"Idempotence failed for form {form}"

    # Method form on String
    assert sz.String("café").utf8_normalize("NFD") == "café".encode()

    # Bytes input
    assert sz.utf8_normalize("café".encode(), "NFC") == "café".encode()

    # Cross-check with Python unicodedata.normalize
    for sample in ("café", "Ångström", "ﬁle", "ẛ̣"):
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            expected = unicodedata.normalize(form, sample).encode("utf-8")
            got = sz.utf8_normalize(sample, form)
            assert got == expected, f"Mismatch for {sample!r} form={form}: {got!r} != {expected!r}"


@pytest.mark.parametrize(
    ("input_str", "form", "expected"),
    [
        ("ﬁ", "NFKD", b"fi"),  # fi ligature compatibility decomposition
        ("ﬁ", "NFKC", b"fi"),  # fi ligature compatibility composition
        ("ﬀ", "NFKD", b"ff"),  # ff ligature
        ("ﬂ", "NFKD", b"fl"),  # fl ligature
        ("café", "NFD", "café".encode()),  # precomposed → decomposed
        ("café", "NFC", "café".encode()),  # decomposed → precomposed
        ("Å", "NFD", "Å".encode()),  # Å → A + ring above
    ],
)
def test_utf8_normalize_expansions(input_str, form, expected):
    """`utf8_normalize` produces the expected bytes for known ligature and accent expansions: fi/ff/fl
    ligatures under NFKD/NFKC, and café/Å under NFD/NFC."""
    assert sz.utf8_normalize(input_str, form) == expected


def test_utf8_find_denormalized_locates_the_first_violation():
    """`utf8_find_denormalized` returns None for already-normalized ASCII and for text already matching
    the requested form, and a valid offset when a precomposed or decomposed café violates the other form."""
    # Pure ASCII is always normalized in every form
    for form in ("NFC", "NFD", "NFKC", "NFKD"):
        assert sz.utf8_find_denormalized("hello", form) is None
        assert sz.utf8_find_denormalized("", form) is None

    # A precomposed character (U+00E9 é) is valid NFC but is a violation for NFD
    precomposed = "café"  # NFC: already composed
    assert sz.utf8_find_denormalized(precomposed, "NFC") is None
    nfd_violation = sz.utf8_find_denormalized(precomposed, "NFD")
    assert nfd_violation == len("caf")

    # A decomposed sequence (e + combining accent) is valid NFD but violates NFC
    decomposed = "café"  # NFD: e + combining acute
    assert sz.utf8_find_denormalized(decomposed, "NFD") is None
    nfc_violation = sz.utf8_find_denormalized(decomposed, "NFC")
    assert nfc_violation == len("cafe")

    # Method form on String
    assert sz.String("hello").utf8_find_denormalized("NFC") is None

    # Bytes input
    assert sz.utf8_find_denormalized(b"hello", "NFD") is None

    # fi ligature (U+FB01) is not NFKD-normalized
    assert sz.utf8_find_denormalized("ﬁ", "NFKD") is not None
    # But "fi" as two plain ASCII chars IS NFKD-normalized
    assert sz.utf8_find_denormalized("fi", "NFKD") is None

    # ValueError on unknown form
    with pytest.raises(ValueError, match="unknown form"):
        sz.utf8_find_denormalized("hello", "XYZ")


DEFAULT_IGNORABLE_RANGES = [
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
]
"""Default_Ignorable_Code_Point of DerivedCoreProperties.txt, the same from Unicode 15 through 17."""


def nfkc_casefold_reference(text: str) -> str:
    """toNFKC_Casefold rebuilt from `unicodedata`: NFKC and full case folding repeated to a fixed point, with
    every default-ignorable codepoint dropped first, so the codepoints it separated compose."""

    def without_ignorables(text: str) -> str:
        return "".join(c for c in text if not any(first <= ord(c) <= last for first, last in DEFAULT_IGNORABLE_RANGES))

    previous, text = None, without_ignorables(text)
    while text != previous:
        previous = text
        text = without_ignorables(unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold()))
    return text


NFKC_CASEFOLD_TEXTS = [
    "",
    "Hello, World",
    "Straße ẞ",  # sharp s and its capital fold to "ss"
    "ﬁle Ⅳ ① ㎡",  # ligature, Roman numeral, circled digit, square metre
    "İstanbul",  # capital I with dot folds to i and a combining dot
    "J\u00ad\u030c",  # the soft hyphen goes, so J and the caron compose into U+01F0
    "zero\u200bwidth\ufeff joiners \u2060",  # default ignorables vanish
    "ΣΑΣ Ａｂｃ",  # Greek capitals and fullwidth Latin
    "café 日本 \U0001f600",
]
"""Well-formed text through every step of NFKC_Casefold, all assigned before Unicode 15."""


def test_utf8_normalize_nfkc_casefold():
    """NFKC_Casefold folds case, expands compatibility characters and drops default ignorables, as a
    `unicodedata` rebuild of toNFKC_Casefold does, through `sz.utf8_normalize`, `Strings.normalize` and the
    quick check."""
    expected = [nfkc_casefold_reference(text) for text in NFKC_CASEFOLD_TEXTS]
    assert [sz.utf8_normalize(text, "NFKC_Casefold").decode() for text in NFKC_CASEFOLD_TEXTS] == expected
    assert [str(text) for text in sz.Strings(NFKC_CASEFOLD_TEXTS).normalize("NFKC_Casefold")] == expected
    assert sz.utf8_find_denormalized("strasse", "NFKC_Casefold") is None
    assert sz.utf8_find_denormalized("Strasse", "NFKC_Casefold") == 0


# endregion Unit


# region Conformance


def test_utf8_normalize_official_conformance(normalization_cases):
    """Authoritative NFC/NFD/NFKC/NFKD conformance against the official NormalizationTest.txt.

    Version-pinned to the project's target Unicode 17.0 and independent of ICU's or the host Python's
    Unicode version, this is the normalization analogue of the *BreakTest.txt segmentation suites: for every
    listed source string, each form must reproduce the file's expected column bit-exactly.
    """
    cases = normalization_cases

    failures = []
    for source, nfc, nfd, nfkc, nfkd in cases:
        expected_by_form = {"NFC": nfc, "NFD": nfd, "NFKC": nfkc, "NFKD": nfkd}
        for form, expected_text in expected_by_form.items():
            expected = expected_text.encode("utf-8")
            got = sz.utf8_normalize(source, form)
            if got != expected:
                codepoints = " ".join(f"{ord(character):04X}" for character in source)
                failures.append((form, codepoints, expected.hex(), got.hex()))

    assert not failures, (
        f"NormalizationTest.txt conformance failures ({len(failures)} / {len(cases)} cases). First 10: {failures[:10]}"
    )


def test_utf8_normalize_canonical_ordering(rng: Random, combining_classes):
    """Independent canonical-ordering invariant: within each combining run, NFD output must order marks by
    non-decreasing Canonical_Combining_Class. Checked over random non-canonical combining scrambles, using the
    CCC table directly and needing no external normalizer."""
    for text in combining_scrambles(combining_classes, rng, scaled_iterations(300)):
        normalized = sz.utf8_normalize(text, "NFD").decode("utf-8")
        previous_class = 0
        for character in normalized:
            combining_class = combining_classes.get(ord(character), 0)
            if combining_class == 0:
                previous_class = 0
                continue
            assert combining_class >= previous_class, "Non-canonical CCC order in NFD of {}: {}".format(
                " ".join(f"{ord(c):04X}" for c in text), " ".join(f"{ord(c):04X}" for c in normalized)
            )
            previous_class = combining_class


# endregion Conformance


# region Oracles


@pytest.mark.parametrize("form", ["NFC", "NFD", "NFKC", "NFKD", "NFKC_Casefold"])
def test_utf8_normalize_all_codepoints_icu(form: str):
    """Exhaustive single-codepoint normalization vs ICU's Normalizer2, for every codepoint assigned in the
    locally-installed ICU's Unicode version.

    StringZilla targets a newer Unicode than many ICU builds ship; codepoints unassigned in the local ICU are
    skipped via `Char.isdefined` rather than flagged as spurious mismatches. This is the version-pinned twin
    of the case-folding all-codepoints sweep, independent of the host Python's `unicodedata` version.
    """
    icu = pytest.importorskip("icu", reason="PyICU is not installed")
    normalize = icu_normalizer(form)

    mismatches = []
    for codepoint in range(0x110000):
        if 0xD800 <= codepoint <= 0xDFFF:  # surrogates are not valid in UTF-8
            continue
        if not icu.Char.isdefined(codepoint):  # skip codepoints unassigned in the local ICU's Unicode version
            continue
        char = chr(codepoint)
        expected = normalize(char).encode("utf-8")
        got = sz.utf8_normalize(char, form)
        if got != expected:
            mismatches.append((f"U+{codepoint:04X}", expected.hex(), got.hex()))

    assert not mismatches, (
        f"{len(mismatches)} codepoints differ from ICU {form} (icu unicode {icu.UNICODE_VERSION}). "
        f"First 10: {mismatches[:10]}"
    )


@pytest.mark.parametrize("form", ["NFC", "NFD", "NFKC", "NFKD"])
def test_utf8_normalize_hangul_syllables(form: str):
    """Exhaustive sweep over the Hangul syllable block, precomposed and decomposed, vs
    `unicodedata.normalize`.

    Hangul is algorithmic and absent from the generated tables, so the whole block is reconstructed from the
    UAX #15 jamo constants alone - a path neither the table-driven sweeps nor `NormalizationTest.txt` pin
    down. Feeding each syllable's NFD form back in exercises composition as well as decomposition. The block
    has been frozen since Unicode 2.0, so the host Python's `unicodedata` is a version-independent oracle
    here, and unlike the ICU sweep this needs no optional dependency. The range overruns the block on both
    sides, so an off-by-one in the syllable count shows up as an unassigned codepoint being decomposed.
    """
    mismatches = []
    for codepoint in range(0xABFF, 0xD7B0):
        syllable = chr(codepoint)
        for source in (syllable, unicodedata.normalize("NFD", syllable)):
            expected = unicodedata.normalize(form, source).encode("utf-8")
            got = sz.utf8_normalize(source, form)
            if got != expected:
                mismatches.append((f"U+{codepoint:04X}", expected.hex(), got.hex()))

    assert not mismatches, (
        f"{len(mismatches)} Hangul codepoints differ from unicodedata {form}. First 10: {mismatches[:10]}"
    )


@pytest.mark.parametrize("form", ["NFC", "NFD", "NFKC", "NFKD", "NFKC_Casefold"])
def test_utf8_normalize_random_sequences_icu(form: str, rng: Random):
    """Multi-codepoint normalization vs ICU: random base-letter + combining-mark sequences exercise composition
    and canonical ordering across codepoint boundaries, which the exhaustive single-codepoint sweep cannot reach."""
    icu = pytest.importorskip("icu", reason="PyICU is not installed")  # noqa: F841
    normalize = icu_normalizer(form)

    # Bases + combining marks all predate Unicode 15.1, so StringZilla and any modern ICU agree on them.
    bases = "aeiounAEIOUNcsz"
    combining = [chr(cp) for cp in (0x0300, 0x0301, 0x0302, 0x0303, 0x0308, 0x0327, 0x0323)]
    alphabet = list(bases) + combining

    mismatches = []
    for _ in range(scaled_iterations(500)):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 16)))
        expected = normalize(text).encode("utf-8")
        got = sz.utf8_normalize(text, form)
        if got != expected:
            mismatches.append((" ".join(f"{ord(c):04X}" for c in text), expected.hex(), got.hex()))

    assert not mismatches, f"{len(mismatches)} sequences differ from ICU {form}. First 10: {mismatches[:10]}"


def test_utf8_prose_normalizes_like_icu():
    """Realistic paragraphs normalize bit-identically to ICU across all four forms; NFD content is detected."""
    from utf8_helpers import (
        PROSE_DEVANAGARI_TIP,
        PROSE_HOTEL_REVIEW,
        PROSE_RTL_SCRIPTS,
        PROSE_SCIENCE_ABSTRACT,
        icu_normalizer,
    )

    # P1 carries an NFD 'cafe' (e + U+0301), so it is not already NFC.
    assert sz.utf8_find_denormalized(PROSE_HOTEL_REVIEW, "NFC") is not None
    for text in (PROSE_HOTEL_REVIEW, PROSE_SCIENCE_ABSTRACT, PROSE_DEVANAGARI_TIP, PROSE_RTL_SCRIPTS):
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            assert sz.utf8_normalize(text, form) == icu_normalizer(form)(text).encode("utf-8")


# endregion Oracles


# region Backend differential


NORMALIZATION_FORMS = ("NFC", "NFD", "NFKC", "NFKD")


UTF8_NORMALIZE_BACKEND_DIFFERENTIAL_TEXTS = [
    "hello",
    "café",  # precomposed é
    "café",  # decomposed e + combining acute
    "Ångström",
    "ﬁle",  # fi ligature
    "ẛ̣",  # combining-mark stack
    "Straße",
    "ΑΒΓΔ",
    "日本語",
] + vector_width_bracketing_strings()


@pytest.mark.parametrize("form", NORMALIZATION_FORMS)
@pytest.mark.parametrize("text", UTF8_NORMALIZE_BACKEND_DIFFERENTIAL_TEXTS)
def test_utf8_normalize_agrees_across_backends(backend_results, text, form):
    """utf8_normalize must agree across every SIMD backend and match CPython's unicodedata.normalize under
    every config, for precomposed/decomposed forms, ligatures, combining-mark stacks, and inputs
    straddling the 16/32/64-byte SIMD lanes."""
    expected = unicodedata.normalize(form, text).encode("utf-8")
    results = backend_results(lambda capabilities: sz.utf8_normalize(text, form, capabilities=capabilities, out=None))
    for vendor, gpu in enabled_gpus.items():
        stream = getattr(sz.Stream, vendor)(0)
        source = memoryview(sz.memory_copy(text.encode(), gpu, stream=stream))
        growth = 3 if form in ("NFD", "NFC") else 11
        out = sz.memory_copy(len(text.encode()) * growth, gpu, memory=sz.MemoryKind.PINNED, stream=stream)
        length = sz.utf8_normalize(source, form, capabilities=gpu, out=out, stream=stream)
        with pytest.raises(ValueError, match="needs out="):
            sz.utf8_normalize(source, form, capabilities=gpu, stream=stream)
        sz.stream_synchronize(gpu, stream)
        normalized = memoryview(out)
        results[gpu] = bytes(normalized[:length])
    assert_backends_agree(results, oracle=expected, format_inputs=lambda: f"{text!r} form={form}")


@pytest.mark.parametrize("form", NORMALIZATION_FORMS)
@pytest.mark.parametrize("raw", malformed_utf8_corpus())
def test_utf8_normalize_agrees_across_backends_on_malformed_text(backend_results, raw, form):
    """Malformed UTF-8 must normalize identically and never crash across every SIMD backend."""
    results = backend_results(lambda capabilities: sz.utf8_normalize(raw, form, capabilities=capabilities))
    assert_backends_agree(results, format_inputs=lambda: f"{raw.hex()} form={form}")


@pytest.mark.parametrize("form", NORMALIZATION_FORMS)
def test_utf8_normalize_agrees_across_backends_on_random_text(backend_results, rng: Random, form):
    """Random ASCII corpora must normalize identically across every SIMD backend."""
    text = get_random_string(rng)
    results = backend_results(lambda capabilities: sz.utf8_normalize(text, form, capabilities=capabilities))
    assert_backends_agree(results, format_inputs=lambda: f"{text!r} form={form}")


@pytest.mark.parametrize("form", NORMALIZATION_FORMS + ("NFKC_Casefold",))
def test_strings_normalize_agrees_across_backends(backend_results, form: str):
    """`Strings.normalize` brings a whole collection into `form` in one call, agreeing across every backend and
    GPU with `unicodedata.normalize`, or the rebuild of toNFKC_Casefold, over a tape and a slice whose offsets
    start past zero, while a GPU refuses strings in host memory."""
    texts = UTF8_NORMALIZE_BACKEND_DIFFERENTIAL_TEXTS + NFKC_CASEFOLD_TEXTS
    reference = nfkc_casefold_reference if form == "NFKC_Casefold" else lambda text: unicodedata.normalize(form, text)
    expected = [reference(text) for text in texts]

    def normalize(capabilities, stream=None):
        whole = sz.Strings(texts).to_tape(capabilities, stream=stream)
        padded = sz.Strings(["skipped"] + texts).to_tape(capabilities, stream=stream)
        whole = whole.normalize(form, capabilities=capabilities, stream=stream)
        borrowed = padded[1:].normalize(form, capabilities=capabilities, stream=stream)
        sz.stream_synchronize(capabilities, stream)
        return [str(text) for text in whole], [str(text) for text in borrowed]

    results = backend_results(normalize)
    for vendor, gpu in enabled_gpus.items():
        stream = getattr(sz.Stream, vendor)(0)
        results[gpu] = normalize(gpu, stream)
        with pytest.raises(BufferError):
            sz.Strings(texts).normalize(form, capabilities=gpu, stream=stream)
    assert_backends_agree(results, oracle=(expected, expected))


# endregion Backend differential
