"""The permutations that sort strings.

File: mojo/stringzilla/sort.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import (
    Capabilities,
    Error,
    Input,
    Size,
    StreamHandle,
    StringsView,
    _check,
    _input_slot,
    _require,
)

comptime SortOrderKernel = def(
    Input, Size, c_int, Pointer[Size, MutAnyOrigin], Int, Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The strings, how many leading places to fill, whether to reverse, the order, and the allocator."""


@fieldwise_init
struct SortDirection(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The order `argsort` arranges strings in."""

    var code: c_int
    """Whether C reverses the order."""

    comptime ASCENDING = Self(0)
    """Smallest first."""
    comptime DESCENDING = Self(1)
    """Largest first."""


def argsort(
    strings: StringsView[_],
    order: Span[mut=True, Int, _],
    top_count: Int,
    direction: SortDirection,
    stream: Stream[_],
) raises Error:
    """Finds the permutation sorting strings as `memcmp` compares them, keeping the order of equal ones. Calls `sz_sort_order_best`.

    Args:
        strings: The strings.
        order: The index of the string for each place.
        top_count: How many leading places to sort, or zero for all.
        direction: Whether the smallest or the largest come first.
        stream: Where to compute; scratch comes from the heap.

    Raises:
        `UNEXPECTED_DIMENSIONS` for fewer places than strings.
    """
    _require(len(order) >= len(strings), "sz_sort_order")
    _check(
        stream.library()
        .symbols()
        .sort_order(
            _input_slot(strings),
            top_count,
            direction.code,
            order.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            0,
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_sort_order",
    )


def argsort_utf8_uncased(
    strings: StringsView[_],
    order: Span[mut=True, Int, _],
    top_count: Int,
    direction: SortDirection,
    stream: Stream[_],
) raises Error:
    """Finds the permutation sorting strings by their case-folded runes, keeping the order of equal ones. Calls `sz_sort_uncased_order_best`.

    Args:
        strings: The strings.
        order: The index of the string for each place.
        top_count: How many leading places to sort, or zero for all.
        direction: Whether the smallest or the largest come first.
        stream: Where to compute; scratch comes from the heap.

    Raises:
        `UNEXPECTED_DIMENSIONS` for fewer places than strings.
    """
    _require(len(order) >= len(strings), "sz_sort_uncased_order")
    _check(
        stream.library()
        .symbols()
        .sort_uncased_order(
            _input_slot(strings),
            top_count,
            direction.code,
            order.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            0,
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_sort_uncased_order",
    )
