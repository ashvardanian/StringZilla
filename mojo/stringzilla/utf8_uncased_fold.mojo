"""Unicode case folding of UTF-8 text.

File: mojo/stringzilla/utf8_uncased_fold.mojo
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

comptime UTF8UncasedFoldKernel = def(
    Input, Size, Output, Pointer[Size, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The source, its length, the target, and the bytes written."""


def utf8_uncased_fold(
    text: StringView[_], target: Span[mut=True, UInt8, _], mut written: Int, stream: Stream[_]
) raises Error:
    """Folds the case of a text by the full Unicode rules. Calls `sz_utf8_uncased_fold_best`.

    Args:
        text: The text.
        target: Room for three times its bytes.
        written: How many of them the text took, in memory the device reaches.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a target that the worst case would overrun.
    """
    _require(len(target) // 3 >= len(text), "sz_utf8_uncased_fold")
    _check(
        stream.library()
        .symbols()
        .utf8_uncased_fold(
            text._input(), len(text), _output(target), _slot(written), stream.capabilities(), stream.handle()
        ),
        "sz_utf8_uncased_fold",
    )
