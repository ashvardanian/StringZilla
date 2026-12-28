"""Equality and lexicographic order of two strings, byte by byte.

File: mojo/stringzilla/compare.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import Capabilities, Error, Input, Ordering, Size, StreamHandle, StringView, _check, _slot

comptime EqualKernel = def(Input, Input, Size, Pointer[c_int, MutAnyOrigin], Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""Two strings of one length, that length, and whether they match."""

comptime OrderKernel = def(
    Input, Size, Input, Size, Pointer[Ordering, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""Two strings with their lengths, and which comes first."""


def equal(first: StringView[_], second: StringView[_], stream: Stream[_]) raises Error -> Bool:
    """Whether two strings hold the same bytes. Calls `sz_equal_best` for strings of one length.

    Args:
        first: One string.
        second: The other.
        stream: Where to compute.

    Returns:
        True when they do.
    """
    if len(first) != len(second):
        return False
    var result = c_int(0)
    _check(
        stream.library()
        .symbols()
        .equal(first._input(), second._input(), len(first), _slot(result), stream.capabilities(), stream.handle()),
        "sz_equal",
    )
    return result != 0


def order(first: StringView[_], second: StringView[_], stream: Stream[_]) raises Error -> Ordering:
    """Compares two strings as `memcmp` does, a prefix before what extends it. Calls `sz_order_best`.

    Args:
        first: One string.
        second: The other.
        stream: Where to compute.

    Returns:
        Which comes first.
    """
    var result = Ordering.EQUAL
    _check(
        stream.library()
        .symbols()
        .order(
            first._input(),
            len(first),
            second._input(),
            len(second),
            _slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_order",
    )
    return result
