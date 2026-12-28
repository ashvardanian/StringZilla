"""Edit distances between many queries and many candidates.

File: mojo/stringzilla/levenshtein.mojo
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
    _input_slot,
    _optional_input,
    _optional_output,
    _output,
    _output_slot,
    _require,
    _slot,
)


@fieldwise_init
struct LevenshteinSymbol(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What an edit distance counts: `sz_levenshtein_symbol_t`."""

    var code: c_int
    """The `sz_levenshtein_symbol_t` value."""
    comptime BYTES = Self(0)
    """Bytes."""
    comptime RUNES = Self(1)
    """UTF-8 runes, each ill-formed part as one U+FFFD."""


# region Signatures

comptime LevenshteinInitKernel = def(Output, Input, LevenshteinSymbol, Int, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the queries, their symbols, the allocator, and the capabilities."""

comptime LevenshteinWorkspaceKernel = def(Input, Size, Size, Pointer[Workspace, MutAnyOrigin], StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the strings of a call and their bytes, and the scratch."""

comptime LevenshteinDistancesKernel = def(
    Input, Input, Optional[Input], Optional[Input], Size, Output, Size, Optional[Output], Size, StreamHandle
) thin abi("C") -> c_int
"""The engine, the candidates, their symbols and order, the bound, the distances with their stride, and the scratch."""

comptime LevenshteinFreeKernel = def(Output, StreamHandle) thin abi("C") -> None
"""The engine, whose block it frees."""


struct _LevenshteinEngine(Movable):
    """`sz_levenshtein_engine_t`, its fields named only where a check reads them."""

    var tables: Array[UInt64, 4]
    var count: Size
    var symbol: c_int
    var reserved: c_int
    var memory: Array[UInt64, 8]

    def __init__(out self):
        self.tables = Array[UInt64, 4](fill=0)
        self.count = Size(0)
        self.symbol = c_int(0)
        self.reserved = c_int(0)
        self.memory = Array[UInt64, 8](fill=0)


# endregion Signatures


struct LevenshteinEngine[vendor: Capabilities](Movable):
    """Queries prepared once, scored against any number of candidates: `sz_levenshtein_engine_t`.

    No verb writes it, so any number of threads and streams share it, each call in a workspace of its own.

    Parameters:
        vendor: Whose streams it takes.
    """

    var _engine: _LevenshteinEngine
    var _library: Library

    def __init__(
        out self, queries: StringsView[_], symbol: LevenshteinSymbol, stream: Stream[Self.vendor]
    ) raises Error:
        """Prepares queries. Calls `sz_levenshtein_engine_init`.

        Args:
            queries: The strings every candidate is scored against.
            symbol: Whether distances count bytes or runes.
            stream: Where to compute; memory comes from the heap, and on a GPU from its pool.
        """
        self._engine = _LevenshteinEngine()
        self._library = stream.library()
        _check(
            stream.library()
            .symbols()
            .levenshtein_engine_init(
                _output_slot(self._engine), _input_slot(queries), symbol, 0, stream.capabilities(), stream.handle()
            ),
            "sz_levenshtein_engine_init",
        )

    def __deinit__(deinit self):
        """Frees the block. Calls `sz_levenshtein_engine_free`."""
        self._library.symbols().levenshtein_engine_free(_output_slot(self._engine), 0)

    def queries_count(self) -> Int:
        """The queries, the first axis of every output.

        Returns:
            Their count.
        """
        return self._engine.count

    def symbol(self) -> LevenshteinSymbol:
        """What distances count.

        Returns:
            The symbol.
        """
        return LevenshteinSymbol(self._engine.symbol)

    def distances_workspace(
        self, candidates_count: Int, candidates_bytes: Int, stream: Stream[Self.vendor]
    ) raises Error -> Workspace:
        """Sizes the scratch of a call from the size of its input alone. Calls `sz_levenshtein_distances_workspace`.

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
            .levenshtein_distances_workspace(
                _input_slot(self._engine), candidates_count, candidates_bytes, _slot(workspace), stream.handle()
            ),
            "sz_levenshtein_distances_workspace",
        )
        return workspace

    def distances[
        counts_origin: ImmOrigin, order_origin: ImmOrigin, //
    ](
        self,
        candidates: StringsView[_],
        symbol_counts: Span[Int, counts_origin],
        order: Span[Int, order_origin],
        bound: Int,
        distances: Span[mut=True, Int, _],
        distances_stride: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Computes the edit distance of every query to every candidate. Calls `sz_levenshtein_distances`.

        Parameters:
            counts_origin: Where `symbol_counts` lives, inferred.
            order_origin: Where `order` lives, inferred.

        Args:
            candidates: The strings to score.
            symbol_counts: The symbols of each candidate, or empty to count them.
            order: The order to visit candidates in, shortest first runs fastest, or empty to let the call choose.
            bound: The largest distance to report exactly; anything past it reads `bound + 1`, and `Int.max` keeps all exact.
            distances: A row per query, a value per candidate.
            distances_stride: The bytes from one row to the next.
            workspace: The bytes `distances_workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes, or an order past the candidates.
        """
        var visits = len(order) == 0 or len(order) == len(candidates)
        comptime if Self.vendor == Capabilities.CPUS:
            for index in order:
                visits = visits and 0 <= index < len(candidates)
        _require(
            visits
            and (len(symbol_counts) == 0 or len(symbol_counts) == len(candidates))
            and (
                not len(candidates)
                or _covers(
                    len(distances) * size_of[Int](),
                    self._engine.count,
                    distances_stride,
                    len(candidates) * size_of[Int](),
                )
            ),
            "sz_levenshtein_distances",
        )
        _check(
            stream.library()
            .symbols()
            .levenshtein_distances(
                _input_slot(self._engine),
                _input_slot(candidates),
                _optional_input(symbol_counts),
                _optional_input(order),
                bound,
                _output(distances),
                distances_stride,
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_levenshtein_distances",
        )
