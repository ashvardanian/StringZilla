"""UTF-8 codepoint counting and iteration: sz.utf8_count and sz.utf8_codepoints.

Mirrors the C++ test/utf8_runes.cpp translation unit.

Covers: utf8_count and utf8_codepoints on ASCII, multi-byte, and mixed-script text, str/String/bytes
input parity, round-trip fidelity against random valid UTF-8 corpora, malformed-byte safety
including lossy U+FFFD decoding, and cross-backend agreement on curated, malformed, and random
corpora.
Baselines: CPython's own codepoint iteration for valid UTF-8, and cross-backend
self-consistency across every SIMD backend.

Run:
    uv pip install numpy pyarrow pytest pytest-repeat
    uv pip install -e . --force-reinstall --no-build-isolation
    uv run --no-project python -m pytest test/utf8_codepoints.py -q
    STRINGZILLA_SEED=42 STRINGZILLA_SCALE=10 uv run --no-project python -m pytest test/utf8_codepoints.py -q

File: test/utf8_codepoints.py
Author: Ash Vardanian
Date: November 24, 2025
"""

from random import Random

import pytest
from base import (
    assert_backends_agree,
    get_random_string,
    malformed_utf8_corpus,
    scaled_iterations,
    vector_width_bracketing_strings,
)
from utf8_helpers import adversarial_utf8_inputs, random_segmentation_corpus

import stringzilla as sz

# region Unit


def test_utf8_count_counts_scalars_not_bytes():
    """utf8_count returns the Unicode scalar count, not the byte length, across ASCII, multi-byte, and
    mixed-script text, the String method form, and bytes input."""
    # ASCII strings: len == utf8_count
    assert sz.utf8_count("hello") == 5
    assert sz.utf8_count("") == 0
    assert sz.utf8_count("a") == 1

    # Multi-byte UTF-8: character count != byte count
    assert sz.utf8_count("café") == 4  # é is 2 bytes but 1 char
    assert sz.utf8_count("日本語") == 3  # Each CJK char is 3 bytes
    assert sz.utf8_count("🎉") == 1  # Emoji is 4 bytes but 1 char
    assert sz.utf8_count("👨‍👩‍👧") == 5  # Family emoji: 3 people + 2 ZWJ

    # Mixed ASCII and multi-byte
    assert sz.utf8_count("hello世界") == 7  # 5 ASCII + 2 CJK
    assert sz.utf8_count("naïve") == 5  # ï is 2 bytes

    # Method form on String
    assert sz.String("café").utf8_count() == 4

    # Bytes input
    assert sz.utf8_count(b"caf\xc3\xa9") == 4  # café in UTF-8 bytes

    # Various multi-byte sequences
    assert sz.utf8_count("αβγδ") == 4  # Greek letters (2 bytes each)
    assert sz.utf8_count("АБВГ") == 4  # Cyrillic letters (2 bytes each)
    assert sz.utf8_count("𐍈") == 1  # Gothic letter (4 bytes)


def test_utf8_codepoints_match_python_iteration():
    """utf8_codepoints yields one int per Unicode scalar value, matching Python's own iteration."""
    assert list(sz.utf8_codepoints("")) == []
    assert list(sz.utf8_codepoints("AB")) == [65, 66]
    for text in ["café", "日本語", "🎉", "αβγδ", "АБВГ", "𐍈", "hello世界"]:
        assert list(sz.utf8_codepoints(text)) == [ord(c) for c in text]
    # str, String, and bytes inputs agree.
    assert list(sz.utf8_codepoints(sz.String("café"))) == [ord(c) for c in "café"]
    assert list(sz.utf8_codepoints("café".encode())) == [ord(c) for c in "café"]


# endregion Unit


# region Corner cases


def test_utf8_count_round_trip(rng: Random):
    """On valid UTF-8 corpora, utf8_count equals Python's codepoint count for both str and bytes inputs."""
    for _ in range(scaled_iterations(200)):
        raw = random_segmentation_corpus(rng.randint(1, 400), "valid", None, rng)
        text = raw.decode("utf-8")
        assert sz.utf8_count(text) == len(text)
        assert sz.utf8_count(raw) == len(text)


def test_utf8_codepoints_round_trip(rng: Random):
    """On valid UTF-8 corpora, utf8_codepoints reproduces Python's codepoint sequence for str and bytes inputs."""
    for _ in range(scaled_iterations(200)):
        raw = random_segmentation_corpus(rng.randint(1, 400), "valid", None, rng)
        text = raw.decode("utf-8")
        expected = [ord(c) for c in text]
        assert list(sz.utf8_codepoints(text)) == expected
        assert list(sz.utf8_codepoints(raw)) == expected


def test_utf8_count_malformed(rng: Random):
    """Malformed-byte safety: utf8_count must survive the adversarial battery and stay within [0, byte length]."""
    for raw in adversarial_utf8_inputs(rng, random_input_count=scaled_iterations(500)):
        count = sz.utf8_count(raw)
        assert 0 <= count <= len(raw)


def test_utf8_codepoints_malformed(rng: Random):
    """Lossy + total: malformed bytes decode to U+FFFD, iteration never raises, and only scalar values are emitted."""
    assert list(sz.utf8_codepoints(b"a\xffb")) == [0x61, 0xFFFD, 0x62]
    # A truncated tail is one U+FFFD, also when it starts a fresh batch past a full one.
    assert list(sz.utf8_codepoints(b"a\xe2\x82")) == [0x61, 0xFFFD]
    assert list(sz.utf8_codepoints(b"a" * 64 + b"\xe2\x82")) == [0x61] * 64 + [0xFFFD]
    for raw in adversarial_utf8_inputs(rng, random_input_count=scaled_iterations(500)):
        for codepoint in sz.utf8_codepoints(raw):
            assert 0 <= codepoint <= 0x10FFFF
            assert not (0xD800 <= codepoint <= 0xDFFF)


# endregion Corner cases


# region Backend differential


UTF8_CODEPOINTS_BACKEND_DIFFERENTIAL_TEXTS = [
    "hello",
    "café",
    "日本語",
    "🎉",
    "αβγδ",
    "АБВГ",
    "𐍈",
    "hello世界",
    "👨‍👩‍👧",
] + vector_width_bracketing_strings()


@pytest.mark.parametrize("text", UTF8_CODEPOINTS_BACKEND_DIFFERENTIAL_TEXTS)
def test_utf8_count_agrees_across_backends(backend_results, text):
    """utf8_count agrees across every capability_sweep() backend and equals Python's own codepoint count
    for CJK, emoji, ZWJ, and vector-width-boundary text; a divergence is a kernel bug, not a binding bug."""
    results = backend_results(lambda capabilities: sz.utf8_count(text, capabilities=capabilities))
    assert_backends_agree(results, oracle=len(text), format_inputs=lambda: repr(text))


@pytest.mark.parametrize("text", UTF8_CODEPOINTS_BACKEND_DIFFERENTIAL_TEXTS)
def test_utf8_codepoints_agree_across_backends(backend_results, text):
    """utf8_codepoints agrees across every capability_sweep() backend on the same curated text as the
    utf8_count sweep; a divergence is a kernel bug, not a binding bug."""
    results = backend_results(lambda capabilities: list(sz.utf8_codepoints(text, capabilities=capabilities)))
    assert_backends_agree(results, oracle=[ord(c) for c in text], format_inputs=lambda: repr(text))


@pytest.mark.parametrize("raw", malformed_utf8_corpus())
def test_utf8_count_agrees_across_backends_on_malformed_text(backend_results, raw):
    """utf8_count agrees across every capability_sweep() backend on the malformed-byte corpus and never
    crashes; a divergence is a kernel bug, not a binding bug."""
    results = backend_results(lambda capabilities: sz.utf8_count(raw, capabilities=capabilities))
    assert_backends_agree(results, format_inputs=lambda: raw.hex())
    assert 0 <= next(iter(results.values())) <= len(raw)


@pytest.mark.parametrize("raw", malformed_utf8_corpus())
def test_utf8_codepoints_agree_across_backends_on_malformed_text(backend_results, raw):
    """utf8_codepoints agrees across every capability_sweep() backend on the malformed-byte corpus, never
    crashes, and only emits valid, non-surrogate Unicode scalar values; a divergence is a kernel bug, not
    a binding bug."""
    results = backend_results(lambda capabilities: list(sz.utf8_codepoints(raw, capabilities=capabilities)))
    assert_backends_agree(results, format_inputs=lambda: raw.hex())
    for codepoint in next(iter(results.values())):
        assert 0 <= codepoint <= 0x10FFFF
        assert not (0xD800 <= codepoint <= 0xDFFF)


def test_utf8_count_agrees_across_backends_on_random_text(backend_results, rng: Random):
    """utf8_count agrees across every capability_sweep() backend and with Python's own codepoint count
    for random ASCII corpora; a divergence is a kernel bug, not a binding bug."""
    text = get_random_string(rng)
    results = backend_results(lambda capabilities: sz.utf8_count(text, capabilities=capabilities))
    assert_backends_agree(results, oracle=len(text), format_inputs=lambda: repr(text))


# endregion Backend differential


# region Generated assembly


def test_utf8_find_malformed_simd_asm_no_hot_loop_spills():
    """Compiled x86-64 Haswell/Ice Lake UTF-8 validation loops keep constants in SIMD registers with
    zero stack spills, zero RIP-relative constant reloads, and compact L1i single-exit codegen."""
    import os
    import platform
    import re
    import shutil
    import subprocess

    if platform.machine() not in ("x86_64", "AMD64"):
        pytest.skip("x86-64 assembly check")
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    include_dir = os.path.join(repo_root, "include")
    c_dir = os.path.join(repo_root, "c")
    if compiler is None or not os.path.isdir(include_dir) or not os.path.isdir(c_dir):
        pytest.skip("C compiler or repository headers unavailable")

    checks = [
        (
            "haswell",
            ["-O2", "-march=haswell", "-DSTRINGZILLA_TARGET_HASWELL=1"],
            "stringzilla/utf8_runes/haswell.h",
            "sz_utf8_find_malformed_haswell_",
            ("vpshufb", "vptest"),
        ),
        (
            "icelake",
            ["-O2", "-march=icelake-server", "-DSTRINGZILLA_TARGET_ICELAKE=1"],
            "stringzilla/utf8_runes/icelake.h",
            "sz_utf8_find_malformed_icelake_",
            ("vpermt2b", "vpternlog", "vpshufb"),
        ),
    ]
    for name, flags, header, fn, expected_ops in checks:
        source = f"#include <{header}>\nsz_cptr_t entry(sz_cptr_t t, sz_size_t n) {{ return {fn}(t, n); }}\n"
        asm = subprocess.check_output(
            [compiler, "-x", "c", "-S", "-o", "-", f"-I{include_dir}", f"-I{c_dir}", *flags, "-"],
            input=source,
            text=True,
        )
        match = re.search(r"^entry:[^\n]*\n(.*?)(?:^\s*\.size\s+entry|^\.Lfunc_end)", asm, re.M | re.S)
        assert match is not None, f"{name}: entry symbol missing in generated assembly"
        body = match.group(1).splitlines()
        insns = [line.strip() for line in body if line.strip() and not line.strip().startswith(".")]
        # Single serial-DFA fallback exit keeps each SIMD kernel compact in L1i (< 500 insns).
        assert len(insns) < 500, f"{name}: bloated to {len(insns)} instructions"

        # Isolate the contiguous 64B hot-loop cluster (gaps > 30 insns split off the 32B tail).
        shuf_idxs = [i for i, line in enumerate(insns) if "vpshufb" in line]
        assert shuf_idxs, f"{name}: missing vpshufb in generated assembly"
        cluster_end = shuf_idxs[0]
        for idx in shuf_idxs[1:]:
            if idx - cluster_end <= 30:
                cluster_end = idx
            else:
                break
        start = max(0, shuf_idxs[0] - 10)
        end = min(len(insns), cluster_end + 15)
        hot = insns[start:end]
        for opcode in expected_ops:
            assert any(opcode in line for line in hot), f"{name}: missing {opcode} in SIMD hot loop"
        spills = [line for line in hot if "(%rsp)" in line or "(%rbp)" in line]
        rip_loads = [line for line in hot if "(%rip)" in line]
        calls = [line for line in hot if line.startswith("call")]
        assert not spills, f"{name} stack spills in SIMD hot loop:\n" + "\n".join(spills)
        assert not rip_loads, f"{name} RIP constant reloads in SIMD hot loop:\n" + "\n".join(rip_loads)
        assert not calls, f"{name} calls in SIMD hot loop:\n" + "\n".join(calls)


# endregion Generated assembly
