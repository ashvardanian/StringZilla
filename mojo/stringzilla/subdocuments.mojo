"""JSON and XML paths selected in many documents.

File: mojo/stringzilla/subdocuments.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.sys.info import size_of

from stringzilla.devices import Stream
from stringzilla.library import Library
from stringzilla.types import (
    Capability,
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


@fieldwise_init
struct SubdocumentsFormat(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A grammar of documents: `sz_subdocuments_format_t`."""

    var code: c_int
    """The `sz_subdocuments_format_t` value."""
    comptime JSON = Self(0)
    """RFC 8259, with RFC 9535 paths."""
    comptime XML = Self(1)
    """XML 1.0, with XPath 1.0 paths."""


@fieldwise_init
struct SubdocumentsOptions(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How JSON walks read what RFC 8259 leaves open: `sz_subdocuments_options_t`."""

    var code: c_int
    """The `sz_subdocuments_options_t` value."""
    comptime NONE = Self(0)
    """Every member of a repeated name is selected."""
    comptime DUPLICATE_NAMES_FIRST = Self(1)
    """Only the first member of a repeated name is."""


# region Signatures

comptime SubdocumentsInitKernel = def(
    Output,
    Input,
    SubdocumentsFormat,
    SubdocumentsOptions,
    Pointer[Size, MutAnyOrigin],
    Int,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""The engine, the paths, the format and options, the first malformed path, the allocator, and the capabilities."""

comptime SubdocumentsWorkspaceKernel = def(Input, Size, Size, Pointer[Workspace, MutAnyOrigin], StreamHandle) thin abi(
    "C"
) -> c_int
"""The engine, the strings of a call and their bytes, and the scratch."""

comptime SubdocumentsContainsKernel = def(
    Input,
    Input,
    Output,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Optional[Output],
    Size,
    StreamHandle,
) thin abi("C") -> c_int
"""The engine, the documents, a bit for each, the first malformed one, the overflow, and the scratch."""

comptime SubdocumentsCountsKernel = def(
    Input,
    Input,
    Output,
    Size,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Optional[Output],
    Size,
    StreamHandle,
) thin abi("C") -> c_int
"""The engine, the strings, the counts with their stride, the first malformed one, the overflow, and the scratch."""

comptime SubdocumentsSearchKernel = def(
    Input,
    Input,
    Optional[Output],
    Size,
    Output,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Optional[Output],
    Size,
    StreamHandle,
) thin abi("C") -> c_int
"""The engine, the strings, room for matches and its size, their offsets, the first malformed one, the overflow, and the scratch."""

comptime SubdocumentsFreeKernel = def(Output, StreamHandle) thin abi("C") -> None
"""The engine, whose block it frees."""


struct _SubdocumentsEngine(Movable):
    """`sz_subdocuments_engine_t`, its fields named only where a check reads them."""

    var tables: Array[UInt32, 43]
    var paths_count: UInt32
    var filters: Array[UInt32, 104]
    var format: c_int
    var memory: Array[UInt64, 8]

    def __init__(out self):
        self.tables = Array[UInt32, 43](fill=0)
        self.paths_count = UInt32(0)
        self.filters = Array[UInt32, 104](fill=0)
        self.format = c_int(0)
        self.memory = Array[UInt64, 8](fill=0)


# endregion Signatures


struct SubdocumentsEngine[vendor: Capability](Movable):
    """JSON or XML paths compiled once, selected in any number of documents: `sz_subdocuments_engine_t`.

    No verb writes it, so any number of threads and streams share it, each call in a workspace of its own.

    Parameters:
        vendor: Whose streams it takes.
    """

    var _engine: _SubdocumentsEngine
    var _library: Library

    def __init__(
        out self,
        paths: StringsView[_],
        format: SubdocumentsFormat,
        options: SubdocumentsOptions,
        mut malformed_index: Int,
        stream: Stream[Self.vendor],
    ) raises Error:
        """Compiles paths. Calls `sz_subdocuments_engine_init`.

        Args:
            paths: One RFC 9535 JSON path or XPath 1.0 path per string.
            format: The grammar of the documents.
            options: How to read what RFC 8259 leaves open.
            malformed_index: The first refused path, when one is.
            stream: Where to compute; memory comes from the heap, and on a GPU from its pool.

        Raises:
            `INVALID_SYNTAX` for a path that is not one, or not supported.
        """
        self._engine = _SubdocumentsEngine()
        self._library = stream.library()
        _check(
            stream.library()
            .symbols()
            .subdocuments_engine_init(
                _output_slot(self._engine),
                _input_slot(paths),
                format,
                options,
                _slot(malformed_index),
                0,
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_subdocuments_engine_init",
        )

    def __deinit__(deinit self):
        """Frees the block. Calls `sz_subdocuments_engine_free`."""
        self._library.symbols().subdocuments_engine_free(_output_slot(self._engine), 0)

    def paths_count(self) -> Int:
        """The paths, which bound every `needle_index`.

        Returns:
            Their count.
        """
        return Int(self._engine.paths_count)

    def format(self) -> SubdocumentsFormat:
        """The grammar of the documents.

        Returns:
            The format.
        """
        return SubdocumentsFormat(self._engine.format)

    def workspace(
        self, documents_count: Int, documents_bytes: Int, stream: Stream[Self.vendor]
    ) raises Error -> Workspace:
        """Sizes the scratch of a call from the size of its input alone. Calls `sz_subdocuments_workspace`.

        Args:
            documents_count: The most documents one call will take.
            documents_bytes: The most bytes they hold together.
            stream: Where the call will compute.

        Returns:
            The scratch, of which a call takes `device.smallest_bytes` or more.
        """
        var workspace = Workspace()
        _check(
            stream.library()
            .symbols()
            .subdocuments_workspace(
                _input_slot(self._engine), documents_count, documents_bytes, _slot(workspace), stream.handle()
            ),
            "sz_subdocuments_workspace",
        )
        return workspace

    def contains(
        self,
        documents: StringsView[_],
        contained: Span[mut=True, UInt8, _],
        mut malformed_index: Int,
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Marks which documents have any match. Calls `sz_subdocuments_contains`.

        Args:
            documents: The documents to search.
            contained: A bit per document, the lowest first.
            malformed_index: The first malformed document, or their count for none, in memory the device reaches.
            overflow: Zero, or how many documents nest deeper than the workspace seats, leaving every output undefined; in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes, or `INVALID_SYNTAX` for a malformed document.
        """
        _require(len(contained) >= (len(documents) + 7) // 8, "sz_subdocuments_contains")
        _check(
            stream.library()
            .symbols()
            .subdocuments_contains(
                _input_slot(self._engine),
                _input_slot(documents),
                _output(contained),
                _slot(malformed_index),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_subdocuments_contains",
        )

    def counts(
        self,
        documents: StringsView[_],
        counts: Span[mut=True, Int, _],
        counts_stride: Int,
        mut malformed_index: Int,
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Counts the matches of every document. Calls `sz_subdocuments_counts`.

        Args:
            documents: The documents to search.
            counts: A count per document.
            counts_stride: The bytes from one count to the next.
            malformed_index: The first malformed document, or their count for none, in memory the device reaches.
            overflow: Zero, or how many documents nest deeper than the workspace seats, leaving every output undefined; in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes, or `INVALID_SYNTAX` for a malformed document.
        """
        _require(
            _covers(len(counts) * size_of[Int](), len(documents), counts_stride, size_of[Int]()),
            "sz_subdocuments_counts",
        )
        _check(
            stream.library()
            .symbols()
            .subdocuments_counts(
                _input_slot(self._engine),
                _input_slot(documents),
                _output(counts),
                counts_stride,
                _slot(malformed_index),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_subdocuments_counts",
        )

    def search(
        self,
        documents: StringsView[_],
        matches: Span[mut=True, Match, _],
        matches_offsets: Span[mut=True, Int, _],
        mut malformed_index: Int,
        mut overflow: Int,
        workspace: Span[mut=True, UInt8, _],
        stream: Stream[Self.vendor],
    ) raises Error:
        """Lists the matches of every document, as many as fit. Calls `sz_subdocuments_search`.

        Args:
            documents: The documents to search.
            matches: Room for the matches, or empty to only size them.
            matches_offsets: Where the matches of each document start, then their total, whether or not they fit.
            malformed_index: The first malformed document, or their count for none, in memory the device reaches.
            overflow: Zero, or how many documents nest deeper than the workspace seats, leaving every output undefined; in memory the device reaches.
            workspace: The bytes `workspace` asks for, aligned to 64, which no other call touches until this one is done.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` for outputs or a workspace shorter than the call takes, or `INVALID_SYNTAX` for a malformed document.
        """
        _require(len(matches_offsets) > len(documents), "sz_subdocuments_search")
        _check(
            stream.library()
            .symbols()
            .subdocuments_search(
                _input_slot(self._engine),
                _input_slot(documents),
                _optional_output(matches),
                len(matches),
                _output(matches_offsets),
                _slot(malformed_index),
                _slot(overflow),
                _optional_output(workspace),
                len(workspace),
                stream.handle(),
            ),
            "sz_subdocuments_search",
        )
