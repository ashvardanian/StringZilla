"""Many regular expressions matched against many haystacks.

File: mojo/stringzilla/regex.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.sys.info import size_of

from stringzilla.devices import Stream
from stringzilla.library import Library
from stringzilla.types import (
    Capability,
    CaseSensitivity,
    Error,
    Input,
    Match,
    Output,
    Size,
    StreamHandle,
    StringsView,
    Workspace,
    _check,
    _covers,
    _input_slot,
    _optional_output,
    _output,
    _output_slot,
    _require,
    _slot,
)

# region Signatures

comptime RegexInitKernel = def(
    Output, Input, CaseSensitivity, Size, Pointer[Size, MutAnyOrigin], Int, Capability, StreamHandle
) thin abi("C") -> c_int
"""The engine, the patterns, their case, the budget, the first malformed one, the allocator, and the capabilities."""

comptime RegexWorkspaceKernel = def(Input, Size, Size, Pointer[Workspace, MutAnyOrigin], StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the strings of a call and their bytes, and the scratch."""

comptime RegexContainsKernel = def(
    Input, Input, Output, Pointer[Size, MutAnyOrigin], Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the haystacks, a bit for each, the overflow, and the scratch."""

comptime RegexCountsKernel = def(
    Input, Input, Output, Size, Pointer[Size, MutAnyOrigin], Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the strings, the counts with their stride, the overflow, and the scratch."""

comptime RegexSearchKernel = def(
    Input, Input, Optional[Output], Size, Output, Pointer[Size, MutAnyOrigin], Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the strings, room for matches and its size, their offsets, the overflow, and the scratch."""

comptime RegexReplaceKernel = def(
    Input,
    Input,
    Input,
    Optional[Output],
    Size,
    Output,
    Pointer[Size, MutAnyOrigin],
    Optional[Output],
    Size,
    StreamHandle,
) thin abi("C") -> c_int
"""The engine, the strings, the replacements, room for the output and its size, its offsets, the overflow, and the scratch."""

comptime RegexExtractKernel = def(
    Input,
    Input,
    Size,
    Optional[Output],
    Size,
    Output,
    Pointer[Size, MutAnyOrigin],
    Optional[Output],
    Size,
    StreamHandle,
) thin abi("C") -> c_int
"""The engine, the haystacks, the pattern, room for groups and its size, their offsets, the overflow, and the scratch."""

comptime RegexFreeKernel = def(Output, StreamHandle) thin abi("C") -> None
"""The engine, whose block it frees."""


struct _RegexEngine(Movable):
    """`sz_regex_engine_t`, its fields named only where a check reads them."""

    var tables: Array[UInt32, 25]
    var patterns_count: UInt32
    var memory: Array[UInt64, 38]

    def __init__(out self):
        self.tables = Array[UInt32, 25](fill=0)
        self.patterns_count = UInt32(0)
        self.memory = Array[UInt64, 38](fill=0)


# endregion Signatures


struct RegexEngine[vendor: Capability](Movable):
    """Regular expressions compiled once, matched against any number of haystacks: `sz_regex_engine_t`.

    No verb writes it, so any number of threads and streams share it, each call in a workspace of its own.

    Parameters:
        vendor: Whose streams it takes.
    """

    var _engine: _RegexEngine
    var _library: Library

    def __init__(
        out self,
        patterns: StringsView[_],
        case_sensitivity: CaseSensitivity,
        matches_budget: Int,
        mut malformed_index: Int,
        stream: Stream[Self.vendor],
    ) raises Error:
        """Compiles patterns. Calls `sz_regex_engine_init`.

        Args:
            patterns: The expressions, of which the first wins a tie.
            case_sensitivity: Whether both sides are folded first.
            matches_budget: The match starts one GPU segment may mark, or zero for the default.
            malformed_index: The first refused pattern, when one is.
            stream: Where to compute; memory comes from the heap, and on a GPU from its pool.

        Raises:
            `INVALID_SYNTAX` for a pattern that is not one.
        """
        self._engine = _RegexEngine()
        self._library = stream.library()
        _check(
            stream.library()
            .symbols()
            .regex_engine_init(
                _output_slot(self._engine),
                _input_slot(patterns),
                case_sensitivity,
                matches_budget,
                _slot(malformed_index),
                0,
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_regex_engine_init",
        )

    def __deinit__(deinit self):
        """Frees the block. Calls `sz_regex_engine_free`."""
        self._library.symbols().regex_engine_free(_output_slot(self._engine), 0)

    def patterns_count(self) -> Int:
        """The patterns, which bound every `needle_index`.

        Returns:
            Their count.
        """
        return Int(self._engine.patterns_count)

    def workspace(
        self, haystacks_count: Int, haystacks_bytes: Int, stream: Stream[Self.vendor]
    ) raises Error -> Workspace:
        """Sizes the scratch of a call from the size of its input alone. Calls `sz_regex_workspace`.

        Args:
            haystacks_count: The most haystacks one call will take.
            haystacks_bytes: The most bytes they hold together.
            stream: Where the call will compute.

        Returns:
            The scratch, of which a call takes `device.smallest_bytes` or more.
        """
        var workspace = Workspace()
        _check(
            stream.library()
            .symbols()
            .regex_workspace(
                _input_slot(self._engine), haystacks_count, haystacks_bytes, _slot(workspace), stream.handle()
            ),
            "sz_regex_workspace",
        )
        return workspace

    def contains(
        self,
        haystacks: StringsView[_],
        contained: Span[mut=True, UInt8, _],
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Marks which haystacks have any match. Calls `sz_regex_contains`.

        Args:
            haystacks: The haystacks to search.
            contained: A bit per haystack, the lowest first.
            overflow: Zero, or how far a GPU round outgrew the budget, leaving every output undefined, in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes.
        """
        _require(len(contained) >= (len(haystacks) + 7) // 8, "sz_regex_contains")
        _check(
            stream.library()
            .symbols()
            .regex_contains(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _output(contained),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_regex_contains",
        )

    def counts(
        self,
        haystacks: StringsView[_],
        counts: Span[mut=True, Int, _],
        counts_stride: Int,
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Counts the matches of every haystack. Calls `sz_regex_counts`.

        Args:
            haystacks: The haystacks to search.
            counts: A count per haystack.
            counts_stride: The bytes from one count to the next.
            overflow: Zero, or how far a GPU round outgrew the budget, leaving every output undefined, in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes.
        """
        _require(
            _covers(len(counts) * size_of[Int](), len(haystacks), counts_stride, size_of[Int]()), "sz_regex_counts"
        )
        _check(
            stream.library()
            .symbols()
            .regex_counts(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _output(counts),
                counts_stride,
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_regex_counts",
        )

    def search(
        self,
        haystacks: StringsView[_],
        matches: Span[mut=True, Match, _],
        matches_offsets: Span[mut=True, Int, _],
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Lists the matches of every haystack, as many as fit. Calls `sz_regex_search`.

        Args:
            haystacks: The haystacks to search.
            matches: Room for the matches, or empty to only size them.
            matches_offsets: Where the matches of each haystack start, then their total, whether or not they fit.
            overflow: Zero, or how far a GPU round outgrew the budget, leaving every output undefined, in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes.
        """
        _require(len(matches_offsets) > len(haystacks), "sz_regex_search")
        _check(
            stream.library()
            .symbols()
            .regex_search(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _optional_output(matches),
                len(matches),
                _output(matches_offsets),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_regex_search",
        )

    def replace(
        self,
        haystacks: StringsView[_],
        replacements: StringsView[_],
        target: Span[mut=True, UInt8, _],
        offsets: Span[mut=True, Int, _],
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Replaces every match by the string of its pattern. Calls `sz_regex_replace`.

        Args:
            haystacks: The strings to rewrite.
            replacements: One per pattern, naming groups as `$1`.
            target: Room for the output, back to back, or empty to only size it.
            offsets: Where each rewritten string starts, then the bytes of all, whether or not they fit.
            overflow: Zero, or how far a GPU round outgrew the budget, leaving every output undefined, in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for offsets, replacements or a workspace shorter than the call takes.
        """
        _require(len(offsets) > len(haystacks), "sz_regex_replace")
        _check(
            stream.library()
            .symbols()
            .regex_replace(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _input_slot(replacements),
                _optional_output(target),
                len(target),
                _output(offsets),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_regex_replace",
        )

    def extract(
        self,
        haystacks: StringsView[_],
        pattern_index: Int,
        groups: Span[mut=True, Match, _],
        groups_offsets: Span[mut=True, Int, _],
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Locates the groups of the first match of one pattern in every haystack. Calls `sz_regex_extract`.

        Args:
            haystacks: The haystacks to search.
            pattern_index: The pattern.
            groups: Room for the whole match and each group that took part, or empty to only size them.
            groups_offsets: Where the rows of each haystack start, then their total, whether or not they fit.
            overflow: Zero, or how far a GPU round outgrew the budget, leaving every output undefined, in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes, or no such pattern.
        """
        _require(len(groups_offsets) > len(haystacks), "sz_regex_extract")
        _check(
            stream.library()
            .symbols()
            .regex_extract(
                _input_slot(self._engine),
                _input_slot(haystacks),
                pattern_index,
                _optional_output(groups),
                len(groups),
                _output(groups_offsets),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_regex_extract",
        )
