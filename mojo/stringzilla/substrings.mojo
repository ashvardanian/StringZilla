"""Many needles searched in many haystacks.

File: mojo/stringzilla/substrings.mojo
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
    _input,
    _input_slot,
    _optional_input,
    _optional_output,
    _output,
    _output_slot,
    _require,
    _slot,
)

comptime SUBSTRINGS_HOT_STATES_AUTO = Int(-1)
"""Fills a fixed budget of dense rows: `STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO`."""


@fieldwise_init
struct SubstringsOverlapPolicy(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which of the overlapping matches count: `sz_substrings_overlap_policy_t`."""

    var code: c_int
    """The `sz_substrings_overlap_policy_t` value."""
    comptime OVERLAPPING = Self(0)
    """Every one."""
    comptime LEFTMOST_LONGEST = Self(1)
    """The leftmost, then the longest."""
    comptime LEFTMOST_FIRST = Self(2)
    """The leftmost, then the earliest needle."""


@fieldwise_init
struct SubstringsBM25(ImplicitlyCopyable, TrivialRegisterPassable):
    """The continuous parameters of BM25: `sz_substrings_bm25_t`."""

    var term_frequency_saturation: Float32
    """How slowly repetitions stop adding score, 1.2 by custom."""
    var length_normalization: Float32
    """How far long documents are discounted, from 0 to 1, 0.75 by custom."""
    var average_document_length: Float32
    """The mean length over the corpus, read only when documents are discounted."""


# region Signatures

comptime SubstringsInitKernel = def(
    Output, Input, CaseSensitivity, SubstringsOverlapPolicy, Size, Size, Size, Int, Capability, StreamHandle
) thin abi("C") -> c_int
"""The engine, the needles, their case and policy, the hot states, both budgets, the allocator, and the capabilities."""

comptime SubstringsWorkspaceKernel = def(Input, Size, Size, Pointer[Workspace, MutAnyOrigin], StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the strings of a call and their bytes, and the scratch."""

comptime SubstringsContainsKernel = def(Input, Input, Output, Optional[Output], Size, StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the haystacks, a bit for each, and the scratch."""

comptime SubstringsCountsKernel = def(
    Input, Input, Output, Size, Pointer[Size, MutAnyOrigin], Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the strings, the counts with their stride, the overflow, and the scratch."""

comptime SubstringsSearchKernel = def(
    Input, Input, Optional[Output], Size, Output, Pointer[Size, MutAnyOrigin], Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the strings, room for matches and its size, their offsets, the overflow, and the scratch."""

comptime SubstringsReplaceKernel = def(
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

comptime SubstringsBM25ScoresKernel = def(
    Input, Input, Optional[Input], Input, Input, Output, Size, Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the haystacks, their lengths, the parameters, the weights, the scores with their stride, and the scratch."""

comptime SubstringsFreeKernel = def(Output, StreamHandle) thin abi("C") -> None
"""The engine, whose block it frees."""


struct _SubstringsEngine(Movable):
    """`sz_substrings_engine_t`, its fields named only where a check reads them."""

    var tables: Array[UInt64, 11]
    var needles_count: UInt32
    var automaton: Array[UInt32, 11]
    var overlap_policy: c_int
    var reserved: UInt32
    var memory: Array[UInt64, 11]

    def __init__(out self):
        self.tables = Array[UInt64, 11](fill=0)
        self.needles_count = UInt32(0)
        self.automaton = Array[UInt32, 11](fill=0)
        self.overlap_policy = c_int(0)
        self.reserved = UInt32(0)
        self.memory = Array[UInt64, 11](fill=0)


# endregion Signatures


struct SubstringsEngine[vendor: Capability](Movable):
    """Needles compiled once, searched in any number of haystacks: `sz_substrings_engine_t`.

    No verb writes it, so any number of threads and streams share it, each call in a workspace of its own.

    Parameters:
        vendor: Whose streams it takes.
    """

    var _engine: _SubstringsEngine
    var _library: Library

    def __init__(
        out self,
        needles: StringsView[_],
        case_sensitivity: CaseSensitivity,
        overlap_policy: SubstringsOverlapPolicy,
        hot_states: Int,
        matches_budget: Int,
        haystacks_budget: Int,
        stream: Stream[Self.vendor],
    ) raises Error:
        """Compiles needles. Calls `sz_substrings_engine_init`.

        Args:
            needles: The strings to look for, none empty.
            case_sensitivity: Whether both sides are folded first, a malformed byte then equalling only the same malformed byte.
            overlap_policy: Which of the overlapping matches count.
            hot_states: The states kept in dense rows, or `SUBSTRINGS_HOT_STATES_AUTO`.
            matches_budget: The matches one GPU round may emit, or zero for the default.
            haystacks_budget: The haystacks one GPU round may carry, or zero for the default.
            stream: Where to compute; memory comes from the heap, and on a GPU from its pool.
        """
        self._engine = _SubstringsEngine()
        self._library = stream.library()
        _check(
            stream.library()
            .symbols()
            .substrings_engine_init(
                _output_slot(self._engine),
                _input_slot(needles),
                case_sensitivity,
                overlap_policy,
                hot_states,
                matches_budget,
                haystacks_budget,
                0,
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_substrings_engine_init",
        )

    def __deinit__(deinit self):
        """Frees the block. Calls `sz_substrings_engine_free`."""
        self._library.symbols().substrings_engine_free(_output_slot(self._engine), 0)

    def needles_count(self) -> Int:
        """The needles, which bound every `needle_index`.

        Returns:
            Their count.
        """
        return Int(self._engine.needles_count)

    def overlap_policy(self) -> SubstringsOverlapPolicy:
        """Which of the overlapping matches count.

        Returns:
            The policy.
        """
        return SubstringsOverlapPolicy(self._engine.overlap_policy)

    def workspace(
        self, haystacks_count: Int, haystacks_bytes: Int, stream: Stream[Self.vendor]
    ) raises Error -> Workspace:
        """Sizes the scratch of a call from the size of its input alone. Calls `sz_substrings_workspace`.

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
            .substrings_workspace(
                _input_slot(self._engine), haystacks_count, haystacks_bytes, _slot(workspace), stream.handle()
            ),
            "sz_substrings_workspace",
        )
        return workspace

    def contains(
        self,
        haystacks: StringsView[_],
        contained: Span[mut=True, UInt8, _],
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Marks which haystacks have any match. Calls `sz_substrings_contains`.

        Args:
            haystacks: The haystacks to search.
            contained: A bit per haystack, the lowest first.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes.
        """
        _require(len(contained) >= (len(haystacks) + 7) // 8, "sz_substrings_contains")
        _check(
            stream.library()
            .symbols()
            .substrings_contains(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _output(contained),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_substrings_contains",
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
        """Counts the matches of every haystack. Calls `sz_substrings_counts`.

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
            _covers(len(counts) * size_of[Int](), len(haystacks), counts_stride, size_of[Int]()),
            "sz_substrings_counts",
        )
        _check(
            stream.library()
            .symbols()
            .substrings_counts(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _output(counts),
                counts_stride,
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_substrings_counts",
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
        """Lists the matches of every haystack, as many as fit. Calls `sz_substrings_search`.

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
        _require(len(matches_offsets) > len(haystacks), "sz_substrings_search")
        _check(
            stream.library()
            .symbols()
            .substrings_search(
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
            "sz_substrings_search",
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
        """Replaces every match by the string of its needle. Calls `sz_substrings_replace`.

        Args:
            haystacks: The strings to rewrite.
            replacements: One per needle, where an empty one deletes.
            target: Room for the output, back to back, or empty to only size it.
            offsets: Where each rewritten string starts, then the bytes of all, whether or not they fit.
            overflow: Zero, or how far a GPU round outgrew the budget, leaving every output undefined, in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for offsets, replacements or a workspace shorter than the call takes, or `UNKNOWN` under a policy that keeps overlaps.
        """
        _require(len(offsets) > len(haystacks), "sz_substrings_replace")
        _check(
            stream.library()
            .symbols()
            .substrings_replace(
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
            "sz_substrings_replace",
        )

    def bm25_scores[
        lengths_origin: ImmOrigin, weights_origin: ImmOrigin, //
    ](
        self,
        haystacks: StringsView[_],
        document_lengths: Span[Float32, lengths_origin],
        parameters: SubstringsBM25,
        needle_weights: Span[Float32, weights_origin],
        scores: Span[mut=True, Float32, _],
        scores_stride: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Scores every haystack against the needles as one BM25 query. Calls `sz_substrings_bm25_scores`.

        Parameters:
            lengths_origin: Where `document_lengths` lives, inferred.
            weights_origin: Where `needle_weights` lives, inferred.

        Args:
            haystacks: The documents.
            document_lengths: The length of each to normalize by, or empty for its bytes.
            parameters: The parameters of the formula.
            needle_weights: A weight per needle.
            scores: A score per haystack.
            scores_stride: The bytes from one score to the next.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for an argument shorter than the call takes.
        """
        _require(
            (len(document_lengths) == 0 or len(document_lengths) >= len(haystacks))
            and len(needle_weights) >= self.needles_count()
            and _covers(len(scores) * size_of[Float32](), len(haystacks), scores_stride, size_of[Float32]()),
            "sz_substrings_bm25_scores",
        )
        _check(
            stream.library()
            .symbols()
            .substrings_bm25_scores(
                _input_slot(self._engine),
                _input_slot(haystacks),
                _optional_input(document_lengths),
                _input_slot(parameters),
                _input(needle_weights),
                _output(scores),
                scores_stride,
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_substrings_bm25_scores",
        )
