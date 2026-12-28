"""N-gram overlaps and MinHash sketches of many strings.

File: mojo/stringzilla/ngrams.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.sys.info import size_of

from stringzilla.devices import Stream
from stringzilla.library import Library
from stringzilla.types import (
    Capabilities,
    Error,
    Input,
    Output,
    Size,
    StreamHandle,
    StringsView,
    Workspace,
    _check,
    _covers,
    _input,
    _input_slot,
    _optional_output,
    _output,
    _output_slot,
    _require,
    _slot,
)

# region Signatures

comptime NgramsInitKernel = def(Output, Input, Input, Size, Size, Int, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the queries, the widths with their count, the budget, the allocator, and the capabilities."""

comptime NgramsOverlapsWorkspaceKernel = def(
    Input, Size, Size, Pointer[Workspace, MutAnyOrigin], StreamHandle
) thin abi("C") -> c_int
"""The engine, the strings of a call and their bytes, and the scratch."""

comptime NgramsSketchesWorkspaceKernel = def(
    Input, Size, Size, Size, Pointer[Workspace, MutAnyOrigin], StreamHandle
) thin abi("C") -> c_int
"""The engine, the strings of a call and their bytes, the bytes of a sketch, and the scratch."""

comptime NgramsOverlapsKernel = def(
    Input, Input, Float32, Output, Size, Size, Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the candidates, the radius, the shares with both strides, and the scratch."""

comptime NgramsSketchesKernel = def(Input, Input, Size, Output, Size, Optional[Output], Size, StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the texts, the bytes of a sketch, the sketches with their stride, and the scratch."""

comptime NgramsFreeKernel = def(Output, StreamHandle) thin abi("C") -> None
"""The engine, whose block it frees."""


struct _NgramsEngine(Movable):
    """`sz_ngrams_engine_t`, its fields named only where a check reads them."""

    var tables: Array[UInt64, 7]
    var count: Size
    var widths_count: Size
    var memory: Array[UInt64, 8]

    def __init__(out self):
        self.tables = Array[UInt64, 7](fill=0)
        self.count = Size(0)
        self.widths_count = Size(0)
        self.memory = Array[UInt64, 8](fill=0)


# endregion Signatures


struct NgramsEngine[vendor: Capabilities](Movable):
    """Queries filed by their N-grams, overlapped with any number of candidates: `sz_ngrams_engine_t`.

    No verb writes it, so any number of threads and streams share it, each call in a workspace of its own.

    Parameters:
        vendor: Whose streams it takes.
    """

    var _engine: _NgramsEngine
    var _library: Library

    def __init__(
        out self,
        queries: StringsView[_],
        window_widths: Span[Int, _],
        candidates_budget: Int,
        stream: Stream[Self.vendor],
    ) raises Error:
        """Files queries. Calls `sz_ngrams_engine_init`.

        Args:
            queries: The strings whose N-grams are filed, or none to only sketch.
            window_widths: The widths of the N-grams in bytes.
            candidates_budget: The candidates one round may carry, or zero for the default.
            stream: Where to compute; memory comes from the heap, and on a GPU from its pool.
        """
        self._engine = _NgramsEngine()
        self._library = stream.library()
        _check(
            stream.library()
            .symbols()
            .ngrams_engine_init(
                _output_slot(self._engine),
                _input_slot(queries),
                _input(window_widths),
                len(window_widths),
                candidates_budget,
                0,
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_ngrams_engine_init",
        )

    def __deinit__(deinit self):
        """Frees the block. Calls `sz_ngrams_engine_free`."""
        self._library.symbols().ngrams_engine_free(_output_slot(self._engine), 0)

    def queries_count(self) -> Int:
        """The queries, the first axis of every overlap.

        Returns:
            Their count.
        """
        return self._engine.count

    def widths_count(self) -> Int:
        """The widths, the last axis of every overlap.

        Returns:
            Their count.
        """
        return self._engine.widths_count

    def overlaps_workspace(
        self, candidates_count: Int, candidates_bytes: Int, stream: Stream[Self.vendor]
    ) raises Error -> Workspace:
        """Sizes the scratch of a call from the size of its input alone. Calls `sz_ngrams_overlaps_workspace`.

        Args:
            candidates_count: The most candidates one call will take.
            candidates_bytes: The most bytes they hold together.
            stream: Where the call will compute.

        Returns:
            The scratch, of which a call takes `device.smallest_bytes` or more.
        """
        var workspace = Workspace()
        _check(
            stream.library()
            .symbols()
            .ngrams_overlaps_workspace(
                _input_slot(self._engine), candidates_count, candidates_bytes, _slot(workspace), stream.handle()
            ),
            "sz_ngrams_overlaps_workspace",
        )
        return workspace

    def sketches_workspace(
        self, texts_count: Int, texts_bytes: Int, slots: Int, stream: Stream[Self.vendor]
    ) raises Error -> Workspace:
        """Sizes the scratch of a call from the size of its input alone. Calls `sz_ngrams_sketches_workspace`.

        Args:
            texts_count: The most texts one call will take.
            texts_bytes: The most bytes they hold together.
            slots: The bytes of a sketch.
            stream: Where the call will compute.

        Returns:
            The scratch, of which a call takes `device.smallest_bytes` or more.
        """
        var workspace = Workspace()
        _check(
            stream.library()
            .symbols()
            .ngrams_sketches_workspace(
                _input_slot(self._engine), texts_count, texts_bytes, slots, _slot(workspace), stream.handle()
            ),
            "sz_ngrams_sketches_workspace",
        )
        return workspace

    def overlaps(
        self,
        candidates: StringsView[_],
        radius: Float32,
        shares: Span[mut=True, Float32, _],
        shares_query_stride: Int,
        shares_candidate_stride: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Computes the share of every query's distinct N-grams each candidate holds, per width. Calls `sz_ngrams_overlaps`.

        Args:
            candidates: The strings to probe.
            radius: The share of a query's N-grams a pair may miss and stay exact.
            shares: A plane per query, a row per candidate, a value per width.
            shares_query_stride: The bytes from one plane to the next.
            shares_candidate_stride: The bytes from one row to the next.
            workspace: The bytes `overlaps_workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes.
        """
        var row_bytes = self._engine.widths_count * size_of[Float32]()
        var shares_bytes = len(shares) * size_of[Float32]()
        _require(
            not len(candidates)
            or (
                _covers(shares_bytes, len(candidates), shares_candidate_stride, row_bytes)
                and _covers(
                    shares_bytes,
                    self._engine.count,
                    shares_query_stride,
                    (len(candidates) - 1) * shares_candidate_stride + row_bytes,
                )
            ),
            "sz_ngrams_overlaps",
        )
        _check(
            stream.library()
            .symbols()
            .ngrams_overlaps(
                _input_slot(self._engine),
                _input_slot(candidates),
                radius,
                _output(shares),
                shares_query_stride,
                shares_candidate_stride,
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_ngrams_overlaps",
        )

    def sketches(
        self,
        texts: StringsView[_],
        slots: Int,
        sketches: Span[mut=True, UInt8, _],
        sketches_stride: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Computes a MinHash sketch of every text. Calls `sz_ngrams_sketches`.

        Args:
            texts: The strings to sketch.
            slots: The bytes of a sketch.
            sketches: A sketch per text.
            sketches_stride: The bytes from one sketch to the next.
            workspace: The bytes `sketches_workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes.
        """
        _require(_covers(len(sketches), len(texts), sketches_stride, slots), "sz_ngrams_sketches")
        _check(
            stream.library()
            .symbols()
            .ngrams_sketches(
                _input_slot(self._engine),
                _input_slot(texts),
                slots,
                _output(sketches),
                sketches_stride,
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_ngrams_sketches",
        )
