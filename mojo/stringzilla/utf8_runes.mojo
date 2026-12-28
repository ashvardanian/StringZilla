"""Counting, seeking and decoding the runes of UTF-8 text.

File: mojo/stringzilla/utf8_runes.mojo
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
    StringsView,
    _check,
    _input_slot,
    _optional_output,
    _output,
    _require,
    _slot,
)

# region Signatures

comptime UTF8CountKernel = def(Input, Size, Pointer[Size, MutAnyOrigin], Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The text, its length, and its runes."""

comptime UTF8CountStringsKernel = def(
    Input, Optional[Input], Size, Optional[Output], Pointer[Size, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The strings, their order, how many to count, the runes of each, and the first ill-formed one."""

comptime UTF8SeekKernel = def(Input, Size, Size, Pointer[Int, MutAnyOrigin], Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The text, its length, the runes to skip, and the address after them or zero."""

comptime UTF8DecodeKernel = def(
    Input,
    Size,
    Output,
    Size,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The text, its length, room for runes with its size, and the runes written and bytes read."""

# endregion Signatures


def utf8_count(text: StringView[_], stream: Stream[_]) raises Error -> Int:
    """Counts the runes of a text, not its bytes. Calls `sz_utf8_count_best`.

    Args:
        text: The text, not validated.
        stream: Where to compute.

    Returns:
        The count.
    """
    var result = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_count(text._input(), len(text), _slot(result), stream.capabilities(), stream.handle()),
        "sz_utf8_count",
    )
    return result


def utf8_count(
    strings: StringsView[_], runes: Span[mut=True, Int, _], mut malformed_index: Int, stream: Stream[_]
) raises Error:
    """Validates every string and counts its runes. Calls `sz_utf8_count_strings_best`.

    Args:
        strings: The strings.
        runes: The runes of each, or empty to validate alone.
        malformed_index: The first ill-formed string, or their count for none.
        stream: Where to compute.

    Raises:
        `INVALID_UTF8` when a string is ill-formed, or `UNEXPECTED_DIMENSIONS` for fewer counts than strings.
    """
    _require(len(runes) == 0 or len(runes) >= len(strings), "sz_utf8_count_strings")
    _check(
        stream.library()
        .symbols()
        .utf8_count_strings(
            _input_slot(strings),
            None,
            len(strings),
            _optional_output(runes),
            _slot(malformed_index),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_count_strings",
    )


def utf8_seek(text: StringView[_], runes: Int, stream: Stream[_]) raises Error -> Optional[Int]:
    """Finds where a rune starts, counting from zero. Calls `sz_utf8_seek_best`.

    Args:
        text: The text.
        runes: How many runes to skip.
        stream: Where to compute.

    Returns:
        The offset in bytes, or none when the text has no more runes than that.
    """
    var position = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_seek(text._input(), len(text), runes, _slot(position), stream.capabilities(), stream.handle()),
        "sz_utf8_seek",
    )
    if position == 0:
        return None
    return position - Int(text._start)


def utf8_decode(
    text: StringView[_], runes: Span[mut=True, UInt32, _], stream: Stream[_]
) raises Error -> Tuple[Int, Int]:
    """Decodes runes until the text ends or the room does, ill-formed bytes as U+FFFD. Calls `sz_utf8_decode_best`.

    Args:
        text: The text.
        runes: Room for the runes.
        stream: Where to compute.

    Returns:
        The runes written and the bytes read, where the next call resumes.
    """
    var runes_count = Int(0)
    var bytes_consumed = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_decode(
            text._input(),
            len(text),
            _output(runes),
            len(runes),
            _slot(runes_count),
            _slot(bytes_consumed),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_decode",
    )
    return (runes_count, bytes_consumed)
