"""Search and order of UTF-8 text that ignore case.

File: mojo/stringzilla/utf8_uncased.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import (
    Capability,
    Error,
    Input,
    Ordering,
    Output,
    Size,
    StreamHandle,
    StringView,
    _check,
    _input_slot,
    _output_slot,
    _slot,
)

comptime UTF8UncasedNeedleInitKernel = def(Input, Size, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""The needle, its length, and where it is prepared."""

comptime UTF8UncasedSearchKernel = def(
    Input, Size, Input, Pointer[Int, MutAnyOrigin], Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The haystack, its length, the prepared needle, the address of the match or zero, and its bytes."""

comptime UTF8FindCasedKernel = def(Input, Size, Pointer[Int, MutAnyOrigin], Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The text, its length, and the address of the first cased rune or zero."""


struct UTF8UncasedNeedle[origin: ImmOrigin](Movable):
    """A needle prepared once for any number of uncased searches: `sz_utf8_uncased_needle_t`.

    Parameters:
        origin: Where its bytes live, which it borrows.
    """

    var _needle: StringView[Self.origin]
    var _metadata: Array[UInt64, 10]

    def __init__(out self, needle: StringView[Self.origin], stream: Stream[_]) raises Error:
        """Prepares a needle. Calls `sz_utf8_uncased_needle_init_best`.

        Args:
            needle: The text to look for.
            stream: Where to compute.
        """
        self._needle = needle
        self._metadata = Array[UInt64, 10](fill=0)
        _check(
            stream.library()
            .symbols()
            .utf8_uncased_needle_init(
                needle._input(), len(needle), _output_slot(self), stream.capabilities(), stream.handle()
            ),
            "sz_utf8_uncased_needle_init",
        )


@fieldwise_init
struct UTF8UncasedMatch(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A match whose length folding may change."""

    var offset: Int
    """Where it starts, in bytes."""
    var length: Int
    """How many bytes it spans."""


def utf8_uncased_search(
    haystack: StringView[_], needle: UTF8UncasedNeedle[_], stream: Stream[_]
) raises Error -> Optional[UTF8UncasedMatch]:
    """Finds the first occurrence of a needle, ignoring case. Calls `sz_utf8_uncased_search_best`.

    Args:
        haystack: Where to search.
        needle: What to look for.
        stream: Where to compute.

    Returns:
        The match, or none.
    """
    var found = Int(0)
    var match_length = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_uncased_search(
            haystack._input(),
            len(haystack),
            _input_slot(needle),
            _slot(found),
            _slot(match_length),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_uncased_search",
    )
    if found == 0:
        return None
    return UTF8UncasedMatch(found - Int(haystack._start), match_length)


def utf8_uncased_order(first: StringView[_], second: StringView[_], stream: Stream[_]) raises Error -> Ordering:
    """Compares two texts by their case-folded runes. Calls `sz_utf8_uncased_order_best`.

    Args:
        first: One text.
        second: The other.
        stream: Where to compute.

    Returns:
        Which comes first.
    """
    var result = Ordering.EQUAL
    _check(
        stream.library()
        .symbols()
        .utf8_uncased_order(
            first._input(),
            len(first),
            second._input(),
            len(second),
            _slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_uncased_order",
    )
    return result


def utf8_find_cased(text: StringView[_], stream: Stream[_]) raises Error -> Optional[Int]:
    """Finds the first rune that has a case. Calls `sz_utf8_find_cased_best`.

    Args:
        text: The text.
        stream: Where to compute.

    Returns:
        Its offset in bytes, or none for a text no folding can change the matches of.
    """
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_find_cased(text._input(), len(text), _slot(found), stream.capabilities(), stream.handle()),
        "sz_utf8_find_cased",
    )
    if found == 0:
        return None
    return found - Int(text._start)
