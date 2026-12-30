"""Substring and byte-set search, and the lazy splits built over it.

File: mojo/stringzilla/find.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.os import abort

from stringzilla.devices import Stream
from stringzilla.types import (
    Byteset,
    Capability,
    Error,
    Input,
    Size,
    StreamHandle,
    StringView,
    StringsView,
    _check,
    _input_slot,
    _require,
    _slot,
)

# region Signatures

comptime FindByteKernel = def(Input, Size, Input, Pointer[Int, MutAnyOrigin], Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The haystack, its length, the byte, and the address of the match or zero."""

comptime FindKernel = def(Input, Size, Input, Size, Pointer[Int, MutAnyOrigin], Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The haystack and the needle with their lengths, and the address of the match or zero."""

comptime FindBytesetKernel = def(Input, Size, Input, Pointer[Int, MutAnyOrigin], Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The haystack, its length, the set, and the address of the match or zero."""

comptime FindStringsKernel = def(
    Input, Optional[Input], Size, Input, Size, Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The strings, their order, how many to search, the needle with its length, and an offset per string."""

# endregion Signatures

# region Searches


def find(
    haystack: StringView[_], needle: StringView[_], stream: Stream[_], *, skip: Int = 0
) raises Error -> Optional[Int]:
    """Finds the first occurrence of a substring. Calls `sz_find_best`.

    Args:
        haystack: Where to search.
        needle: What to look for.
        stream: Where to compute.
        skip: Bytes to pass over at the start.

    Returns:
        Its offset in the whole haystack, or none, as for a `skip` past the end. An empty needle matches at `skip`.
    """
    if skip < 0 or skip > len(haystack):
        return None
    var bytes = haystack.as_bytes()
    var rest = StringView(bytes[skip:])
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .find(
            rest._input(),
            len(rest),
            needle._input(),
            len(needle),
            _slot(found),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_find",
    )
    if found == 0:
        return None
    return found - Int(haystack._start)


def rfind(haystack: StringView[_], needle: StringView[_], stream: Stream[_]) raises Error -> Optional[Int]:
    """Finds the last occurrence of a substring. Calls `sz_rfind_best`.

    Args:
        haystack: Where to search.
        needle: What to look for.
        stream: Where to compute.

    Returns:
        Its offset in bytes, or none. An empty needle matches at the end.
    """
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .rfind(
            haystack._input(),
            len(haystack),
            needle._input(),
            len(needle),
            _slot(found),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_rfind",
    )
    if found == 0:
        return None
    return found - Int(haystack._start)


def find_byte(haystack: StringView[_], needle: UInt8, stream: Stream[_], *, skip: Int = 0) raises Error -> Optional[Int]:
    """Finds the first byte of one value. Calls `sz_find_byte_best`.

    Args:
        haystack: Where to search.
        needle: Its value.
        stream: Where to compute.
        skip: Bytes to pass over at the start.

    Returns:
        Its offset in the whole haystack, or none, as for a `skip` past the end.
    """
    if skip < 0 or skip > len(haystack):
        return None
    var bytes = haystack.as_bytes()
    var rest = StringView(bytes[skip:])
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .find_byte(rest._input(), len(rest), _input_slot(needle), _slot(found), stream.capabilities(), stream.handle()),
        "sz_find_byte",
    )
    if found == 0:
        return None
    return found - Int(haystack._start)


def rfind_byte(haystack: StringView[_], needle: UInt8, stream: Stream[_]) raises Error -> Optional[Int]:
    """Finds the last byte of one value. Calls `sz_rfind_byte_best`.

    Args:
        haystack: Where to search.
        needle: Its value.
        stream: Where to compute.

    Returns:
        Its offset in bytes, or none.
    """
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .rfind_byte(
            haystack._input(),
            len(haystack),
            _input_slot(needle),
            _slot(found),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_rfind_byte",
    )
    if found == 0:
        return None
    return found - Int(haystack._start)


def find_byteset(
    haystack: StringView[_], byteset: Byteset, stream: Stream[_], *, skip: Int = 0
) raises Error -> Optional[Int]:
    """Finds the first byte of a set. Calls `sz_find_byteset_best`.

    Args:
        haystack: Where to search.
        byteset: The values it may have.
        stream: Where to compute.
        skip: Bytes to pass over at the start.

    Returns:
        Its offset in the whole haystack, or none, as for a `skip` past the end.
    """
    if skip < 0 or skip > len(haystack):
        return None
    var bytes = haystack.as_bytes()
    var rest = StringView(bytes[skip:])
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .find_byteset(
            rest._input(), len(rest), _input_slot(byteset), _slot(found), stream.capabilities(), stream.handle()
        ),
        "sz_find_byteset",
    )
    if found == 0:
        return None
    return found - Int(haystack._start)


def rfind_byteset(
    haystack: StringView[_], byteset: Byteset, stream: Stream[_], *, until: Int = Int.max
) raises Error -> Optional[Int]:
    """Finds the last byte of a set. Calls `sz_rfind_byteset_best`.

    Args:
        haystack: Where to search.
        byteset: The values it may have.
        stream: Where to compute.
        until: The last offset to consider.

    Returns:
        Its offset in bytes, or none.
    """
    if until < 0:
        return None
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .rfind_byteset(
            haystack._input(),
            until + 1 if until < len(haystack) else len(haystack),
            _input_slot(byteset),
            _slot(found),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_rfind_byteset",
    )
    if found == 0:
        return None
    return found - Int(haystack._start)


def find_strings(
    strings: StringsView[_], needle: StringView[_], positions: Span[mut=True, Int, _], stream: Stream[_]
) raises Error:
    """Finds a substring in every string, like a `LIKE '%needle%'` filter over a column. Calls `sz_find_strings_best`.

    Args:
        strings: The column to search.
        needle: What to look for.
        positions: The offset of the first match in each string, or -1.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for fewer positions than strings.
    """
    _require(len(positions) >= len(strings), "sz_find_strings")
    _check(
        stream.library()
        .symbols()
        .find_strings(
            _input_slot(strings),
            None,
            len(strings),
            needle._input(),
            len(needle),
            positions.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_find_strings",
    )


# endregion Searches

# region Splits


@fieldwise_init
struct FindSplits[origin: ImmOrigin, vendor: Capability, stream_origin: ImmOrigin](IterableOwned, Iterator, Movable):
    """The parts of a text between the bytes of a set, found as they are asked for and copied nowhere.

    Parameters:
        origin: Where the text lives.
        vendor: The vendor of the stream.
        stream_origin: Where the stream lives.
    """

    comptime Element = Span[UInt8, Self.origin]
    """What iterating hands out."""
    comptime IteratorOwnedType = Self
    """What iterates over it, so that `enumerate` and `zip` take it."""

    var _rest: Optional[Span[UInt8, Self.origin]]
    var _set: Byteset
    var _separator: Optional[Int]
    var _stream: Pointer[Stream[Self.vendor], Self.stream_origin]

    def __iter__(var self) -> Self:
        """The parts, consumed by iterating.

        Returns:
            This iterator.
        """
        return self^

    def __next__(mut self) raises StopIteration -> Span[UInt8, Self.origin]:
        """The next part.

        Returns:
            Its bytes, empty between neighbouring separators.
        """
        if not self._rest:
            raise StopIteration()
        var rest = self._rest.value()
        if not self._separator:
            self._rest = None
            return rest
        var separator = self._separator.value()
        self._rest = rest[separator + 1 :]
        try:
            self._separator = find_byteset(rest[separator + 1 :], self._set, self._stream[])
        except:
            abort("the capabilities `split_byteset` searched with lost their kernel")
        return rest[:separator]


def split_byteset[
    origin: ImmOrigin, vendor: Capability, stream_origin: ImmOrigin, //
](haystack: StringView[origin], byteset: Byteset, ref[stream_origin] stream: Stream[vendor]) raises Error -> FindSplits[
    origin, vendor, stream_origin
]:
    """Splits a text at every byte of a set, lazily and without a copy. Calls `sz_find_byteset_best` once per part.

    Neighbouring separators leave an empty part between them, and so does one at either end of the text.

    Parameters:
        origin: Where the text lives, inferred.
        vendor: The vendor of the stream, inferred.
        stream_origin: Where the stream lives, inferred.

    Args:
        haystack: The text.
        byteset: The separators, each one byte, like `Byteset("\\n")`.
        stream: Where to compute.

    Returns:
        The parts, as spans of the text.
    """
    return FindSplits[origin, vendor, stream_origin](
        _rest=haystack.as_bytes(),
        _set=byteset,
        _separator=find_byteset(haystack, byteset, stream),
        _stream=Pointer(to=stream),
    )


# endregion Splits
