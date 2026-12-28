"""The UAX-14 segments a line may break after of UTF-8 text.

File: mojo/stringzilla/utf8_linebreaks.mojo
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
    _slot,
)

comptime UTF8LinebreaksKernel = def(
    Input, Size, Output, Size, Pointer[Size, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The text, its length, the length of each segment, their capacity, and their count."""


def utf8_linebreaks(text: StringView[_], lengths: Span[mut=True, Int, _], stream: Stream[_]) raises Error -> Int:
    """Splits a text into UAX-14 segments a line may break after. Calls `sz_utf8_linebreaks_best`.

    Args:
        text: The text.
        lengths: The bytes of each segment, back to back from the start of the text.
        stream: Where to compute.

    Returns:
        How many were written. When that fills `lengths`, the next call resumes after their sum.
    """
    var count = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_linebreaks(
            text._input(),
            len(text),
            _output(lengths),
            len(lengths),
            _slot(count),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_linebreaks",
    )
    return count
