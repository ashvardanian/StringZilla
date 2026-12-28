"""The strings two collections share.

File: mojo/stringzilla/intersect.mojo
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
    _slot,
)

comptime IntersectKernel = def(
    Input,
    Input,
    UInt64,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Int,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""Both collections, the seed, the matched pairs, their positions in each, and the allocator."""


def intersect(
    first: StringsView[_],
    second: StringsView[_],
    seed: UInt64,
    first_positions: Span[mut=True, Int, _],
    second_positions: Span[mut=True, Int, _],
    stream: Stream[_],
) raises Error -> Int:
    """Finds the strings both collections hold, each once however often it repeats. Calls `sz_intersect_best`.

    Args:
        first: One collection.
        second: The other.
        seed: Randomizes the hash table against adversarial strings.
        first_positions: Where each shared string is in `first`, with room for the smaller collection.
        second_positions: Where it is in `second`, as long.
        stream: Where to compute; scratch comes from the heap.

    Returns:
        The number of shared strings, which leads both outputs.

    Raises:
        `UNEXPECTED_DIMENSIONS` for outputs shorter than the smaller collection.
    """
    _require(
        min(len(first_positions), len(second_positions)) >= min(len(first), len(second)),
        "sz_intersect",
    )
    var count = Int(0)
    _check(
        stream.library()
        .symbols()
        .intersect(
            _input_slot(first),
            _input_slot(second),
            seed,
            _slot(count),
            first_positions.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            second_positions.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            0,
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_intersect",
    )
    return count
