"""The newlines, white spaces and delimiters of UTF-8 text.

File: mojo/stringzilla/utf8_tokens.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import (
    Capabilities,
    Error,
    Input,
    Output,
    Size,
    StreamHandle,
    StringView,
    _check,
    _output,
    _require,
    _slot,
)

comptime UTF8TokensKernel = def(
    Input,
    Size,
    Output,
    Output,
    Size,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The text, its length, where matches start and how long they are, their capacity, their count, and the bytes read."""


def utf8_newlines(
    text: StringView[_],
    match_offsets: Span[mut=True, Int, _],
    match_lengths: Span[mut=True, Int, _],
    stream: Stream[_],
) raises Error -> Tuple[Int, Int]:
    """Finds all Unicode newlines, CR LF as one. Calls `sz_utf8_newlines_best`.

    Args:
        text: The text.
        match_offsets: Where each starts.
        match_lengths: The bytes of each, with as much room.
        stream: Where to compute.

    Returns:
        The matches written and the bytes read, where the next call resumes.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the outputs differ in length.
    """
    _require(len(match_offsets) == len(match_lengths), "sz_utf8_newlines")
    var matches_count = Int(0)
    var bytes_consumed = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_newlines(
            text._input(),
            len(text),
            _output(match_offsets),
            _output(match_lengths),
            len(match_offsets),
            _slot(matches_count),
            _slot(bytes_consumed),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_newlines",
    )
    return (matches_count, bytes_consumed)


def utf8_whitespaces(
    text: StringView[_],
    match_offsets: Span[mut=True, Int, _],
    match_lengths: Span[mut=True, Int, _],
    stream: Stream[_],
) raises Error -> Tuple[Int, Int]:
    """Finds all Unicode white spaces. Calls `sz_utf8_whitespaces_best`.

    Args:
        text: The text.
        match_offsets: Where each starts.
        match_lengths: The bytes of each, with as much room.
        stream: Where to compute.

    Returns:
        The matches written and the bytes read, where the next call resumes.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the outputs differ in length.
    """
    _require(len(match_offsets) == len(match_lengths), "sz_utf8_whitespaces")
    var matches_count = Int(0)
    var bytes_consumed = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_whitespaces(
            text._input(),
            len(text),
            _output(match_offsets),
            _output(match_lengths),
            len(match_offsets),
            _slot(matches_count),
            _slot(bytes_consumed),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_whitespaces",
    )
    return (matches_count, bytes_consumed)


def utf8_delimiters(
    text: StringView[_],
    match_offsets: Span[mut=True, Int, _],
    match_lengths: Span[mut=True, Int, _],
    stream: Stream[_],
) raises Error -> Tuple[Int, Int]:
    """Finds all Unicode punctuation, symbols and separators. Calls `sz_utf8_delimiters_best`.

    Args:
        text: The text.
        match_offsets: Where each starts.
        match_lengths: The bytes of each, with as much room.
        stream: Where to compute.

    Returns:
        The matches written and the bytes read, where the next call resumes.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the outputs differ in length.
    """
    _require(len(match_offsets) == len(match_lengths), "sz_utf8_delimiters")
    var matches_count = Int(0)
    var bytes_consumed = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_delimiters(
            text._input(),
            len(text),
            _output(match_offsets),
            _output(match_lengths),
            len(match_offsets),
            _slot(matches_count),
            _slot(bytes_consumed),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_delimiters",
    )
    return (matches_count, bytes_consumed)
