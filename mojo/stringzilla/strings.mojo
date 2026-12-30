"""Byte transforms, splits and joins over collections of strings.

File: mojo/stringzilla/strings.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import (
    Byteset,
    Capability,
    Error,
    Input,
    Output,
    Size,
    StreamHandle,
    StringView,
    StringsSpan,
    StringsView,
    Workspace,
    _check,
    _covers,
    _input,
    _input_slot,
    _optional_output,
    _require,
    _slot,
)
from stringzilla.utf8_normalize import NormalForm

# region Signatures


@fieldwise_init
struct EscapeKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A format strings are escaped for: `sz_escape_kind_t`."""

    var code: c_int
    """The `sz_escape_kind_t` value."""
    comptime JSON = Self(0)
    """String bodies of RFC 8259."""
    comptime HEX = Self(1)
    """Two hexadecimal digits per byte."""
    comptime HTML = Self(2)
    """HTML character references."""
    comptime URL = Self(3)
    """Percent-encoding of RFC 3986."""
    comptime CONSOLE = Self(4)
    """Printable bytes, and backslash escapes for the rest."""
    comptime CSV = Self(5)
    """Quoted fields of RFC 4180."""
    comptime JSON_ASCII = Self(6)
    """`JSON`, with every rune past ASCII escaped too."""


@fieldwise_init
struct SplitKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What ends a part: `sz_split_kind_t`."""

    var code: c_int
    """The `sz_split_kind_t` value."""
    comptime EACH = Self(0)
    """Every delimiter, like Python's `bytes.split(sep)`."""
    comptime RUNS = Self(1)
    """Every run of them, with none at the ends, like Python's `bytes.split()`."""


comptime TapeWorkspaceKernel = def(
    Size, Size, Pointer[Size, MutAnyOrigin], Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The strings, their bytes, the payload that always suffices, and the scratch."""

comptime EscapeWorkspaceKernel = def(
    Size, Size, EscapeKind, Pointer[Size, MutAnyOrigin], Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""`TapeWorkspaceKernel` with the format."""

comptime NormalizeWorkspaceKernel = def(
    Size, Size, NormalForm, Pointer[Size, MutAnyOrigin], Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""`TapeWorkspaceKernel` with the form."""

comptime ToTapeKernel = def(
    Input, Optional[Input], Size, Input, Optional[Output], Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""The strings, their order, how many to write, the tape, and the scratch with its bytes."""

comptime EscapeKernel = def(
    Input, Optional[Input], Size, EscapeKind, Input, Optional[Output], Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""`ToTapeKernel` with the format."""

comptime UnescapeKernel = def(
    Input,
    Optional[Input],
    Size,
    EscapeKind,
    Input,
    Pointer[Size, MutAnyOrigin],
    Optional[Output],
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""`EscapeKernel` with the first malformed string."""

comptime LookupKernel = def(
    Input, Optional[Input], Size, Input, Input, Optional[Output], Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""`ToTapeKernel` with the 256 bytes that replace each byte."""

comptime NormalizeKernel = def(
    Input, Optional[Input], Size, NormalForm, Input, Optional[Output], Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""`ToTapeKernel` with the form."""

comptime ToRowsKernel = def(
    Input, Optional[Input], Size, Input, Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The strings, their order, how many to write, the rows, and the longest string."""

comptime SplitKernel = def(
    Input, Size, Input, SplitKind, Input, Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The text, its length, the delimiters, what ends a part, the tape, and the parts."""

comptime SplitLinesKernel = def(Input, Size, Input, Pointer[Size, MutAnyOrigin], Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The text, its length, the tape, and the lines."""

comptime JoinKernel = def(
    Input,
    Size,
    Size,
    Input,
    StringView[ImmUntrackedOrigin],
    Optional[Output],
    Pointer[Size, MutAnyOrigin],
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""The columns, their count and rows, the frames, the text between rows, the output or null, and its bytes."""


@fieldwise_init
struct _Rows(TrivialRegisterPassable):
    """`sz_strings_rows_t`."""

    var data: Int
    var stride: Size
    var width: Size


# endregion Signatures

# region Tapes


def strings_to_tape_workspace(
    count: Int, bytes: Int, mut payload_capacity: Int, stream: Stream[_]
) raises Error -> Workspace:
    """Sizes `strings_to_tape` from the size of its input alone. Calls `sz_strings_to_tape_workspace_best`.

    Args:
        count: The most strings one call will write.
        bytes: The most bytes they hold together.
        payload_capacity: The payload that always suffices; a smaller one may.
        stream: Where the call will compute.

    Returns:
        The scratch to pass, none on the CPU.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .strings_to_tape_workspace(
            count, bytes, _slot(payload_capacity), _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "sz_strings_to_tape_workspace",
    )
    return workspace


def strings_to_tape(
    strings: StringsView[_], tape: StringsSpan[_], workspace: Span[mut=True, UInt8, _], stream: Stream[_]
) raises Error:
    """Copies strings into a tape, as GPUs and Apache Arrow read them. Calls `sz_strings_to_tape_best`.

    Every offset is written, so the last one is the payload the whole output takes.
    When it exceeds the payload of `tape`, only the strings that fit have their bytes: retry with that many.

    Args:
        strings: The strings.
        tape: Where they land.
        workspace: The bytes `strings_to_tape_workspace` asks for, empty on the CPU.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a tape of fewer strings or a short workspace.
    """
    _check(
        stream.library()
        .symbols()
        .strings_to_tape(
            _input_slot(strings),
            None,
            len(strings),
            _input_slot(tape),
            _optional_output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_to_tape",
    )


def strings_escape_workspace(
    count: Int, bytes: Int, kind: EscapeKind, mut payload_capacity: Int, stream: Stream[_]
) raises Error -> Workspace:
    """Sizes `strings_escape` from the size of its input alone. Calls `sz_strings_escape_workspace_best`.

    Args:
        count: The most strings one call will write.
        bytes: The most bytes they hold together.
        kind: The format.
        payload_capacity: The payload that always suffices; a smaller one may.
        stream: Where the call will compute.

    Returns:
        The scratch to pass, none on the CPU.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .strings_escape_workspace(
            count, bytes, kind, _slot(payload_capacity), _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "sz_strings_escape_workspace",
    )
    return workspace


def strings_escape(
    strings: StringsView[_],
    kind: EscapeKind,
    tape: StringsSpan[_],
    workspace: Span[mut=True, UInt8, _],
    stream: Stream[_],
) raises Error:
    """Escapes strings for a format. Calls `sz_strings_escape_best`.

    Every offset is written, so the last one is the payload the whole output takes.
    When it exceeds the payload of `tape`, only the strings that fit have their bytes: retry with that many.

    Args:
        strings: The strings.
        kind: The format.
        tape: Where they land.
        workspace: The bytes `strings_escape_workspace` asks for, empty on the CPU.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a tape of fewer strings or a short workspace.
    """
    _check(
        stream.library()
        .symbols()
        .strings_escape(
            _input_slot(strings),
            None,
            len(strings),
            kind,
            _input_slot(tape),
            _optional_output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_escape",
    )


def strings_unescape_workspace(
    count: Int, bytes: Int, mut payload_capacity: Int, stream: Stream[_]
) raises Error -> Workspace:
    """Sizes `strings_unescape` from the size of its input alone. Calls `sz_strings_unescape_workspace_best`.

    Args:
        count: The most strings one call will write.
        bytes: The most bytes they hold together.
        payload_capacity: The payload that always suffices; a smaller one may.
        stream: Where the call will compute.

    Returns:
        The scratch to pass, none on the CPU.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .strings_unescape_workspace(
            count, bytes, _slot(payload_capacity), _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "sz_strings_unescape_workspace",
    )
    return workspace


def strings_unescape(
    strings: StringsView[_],
    kind: EscapeKind,
    tape: StringsSpan[_],
    mut malformed_index: Int,
    workspace: Span[mut=True, UInt8, _],
    stream: Stream[_],
) raises Error:
    """Reverses the escaping of strings. Calls `sz_strings_unescape_best`.

    Every offset is written, so the last one is the payload the whole output takes.
    When it exceeds the payload of `tape`, only the strings that fit have their bytes: retry with that many.

    Args:
        strings: The strings.
        kind: The format.
        tape: Where they land.
        malformed_index: The first string the format cannot have produced, or their count for none, in memory the device reaches.
        workspace: The bytes `strings_unescape_workspace` asks for, empty on the CPU.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a tape of fewer strings or a short workspace, or `INVALID_UTF8` for a malformed string.
    """
    _check(
        stream.library()
        .symbols()
        .strings_unescape(
            _input_slot(strings),
            None,
            len(strings),
            kind,
            _input_slot(tape),
            _slot(malformed_index),
            _optional_output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_unescape",
    )


def strings_lookup_workspace(
    count: Int, bytes: Int, mut payload_capacity: Int, stream: Stream[_]
) raises Error -> Workspace:
    """Sizes `strings_lookup` from the size of its input alone. Calls `sz_strings_lookup_workspace_best`.

    Args:
        count: The most strings one call will write.
        bytes: The most bytes they hold together.
        payload_capacity: The payload that always suffices; a smaller one may.
        stream: Where the call will compute.

    Returns:
        The scratch to pass, none on the CPU.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .strings_lookup_workspace(
            count, bytes, _slot(payload_capacity), _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "sz_strings_lookup_workspace",
    )
    return workspace


def strings_lookup(
    strings: StringsView[_],
    table: Array[UInt8, 256],
    tape: StringsSpan[_],
    workspace: Span[mut=True, UInt8, _],
    stream: Stream[_],
) raises Error:
    """Replaces every byte of strings through a table. Calls `sz_strings_lookup_best`.

    Every offset is written, so the last one is the payload the whole output takes.
    When it exceeds the payload of `tape`, only the strings that fit have their bytes: retry with that many.

    Args:
        strings: The strings.
        table: The replacement of each byte value.
        tape: Where they land.
        workspace: The bytes `strings_lookup_workspace` asks for, empty on the CPU.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a tape of fewer strings or a short workspace.
    """
    _check(
        stream.library()
        .symbols()
        .strings_lookup(
            _input_slot(strings),
            None,
            len(strings),
            _input_slot(table),
            _input_slot(tape),
            _optional_output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_lookup",
    )


def strings_normalize_workspace(
    count: Int, bytes: Int, form: NormalForm, mut payload_capacity: Int, stream: Stream[_]
) raises Error -> Workspace:
    """Sizes `strings_normalize` from the size of its input alone. Calls `sz_strings_normalize_workspace_best`.

    Args:
        count: The most strings one call will write.
        bytes: The most bytes they hold together.
        form: The form.
        payload_capacity: The payload that always suffices; a smaller one may.
        stream: Where the call will compute.

    Returns:
        The scratch to pass, none on the CPU.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .strings_normalize_workspace(
            count, bytes, form, _slot(payload_capacity), _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "sz_strings_normalize_workspace",
    )
    return workspace


def strings_normalize(
    strings: StringsView[_],
    form: NormalForm,
    tape: StringsSpan[_],
    workspace: Span[mut=True, UInt8, _],
    stream: Stream[_],
) raises Error:
    """Brings strings into a Unicode normalization form. Calls `sz_strings_normalize_best`.

    Every offset is written, so the last one is the payload the whole output takes.
    When it exceeds the payload of `tape`, only the strings that fit have their bytes: retry with that many.

    Args:
        strings: The strings.
        form: The form.
        tape: Where they land.
        workspace: The bytes `strings_normalize_workspace` asks for, empty on the CPU.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a tape of fewer strings or a short workspace.
    """
    _check(
        stream.library()
        .symbols()
        .strings_normalize(
            _input_slot(strings),
            None,
            len(strings),
            form,
            _input_slot(tape),
            _optional_output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_normalize",
    )


def strings_split(
    text: StringView[_], delimiters: Byteset, kind: SplitKind, tape: StringsSpan[_], mut count: Int, stream: Stream[_]
) raises Error:
    """Splits a text at the bytes of a set, copying the parts into a tape. Calls `sz_strings_split_best`.

    Args:
        text: The text.
        delimiters: The bytes that separate parts.
        kind: Whether each of them ends a part, or each run.
        tape: Where the parts land; the length of the text plus one always suffices, over as many bytes as it has.
        count: How many parts the text has, whether or not the tape holds them all.
        stream: Where to compute, a CPU.
    """
    _check(
        stream.library()
        .symbols()
        .strings_split(
            text._input(),
            len(text),
            _input_slot(delimiters),
            kind,
            _input_slot(tape),
            _slot(count),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_split",
    )


def strings_split_lines(text: StringView[_], tape: StringsSpan[_], mut count: Int, stream: Stream[_]) raises Error:
    """Splits a text into lines, copying them into a tape. Calls `sz_strings_split_lines_best`.

    Lines end where Python's `str.splitlines` ends them, so at Unicode separators and form feeds too.
    To split at line feeds alone, use `split_byteset` or `strings_split`.

    Args:
        text: The text.
        tape: Where the lines land without their breaks; the length of the text always suffices.
        count: How many lines the text has, whether or not the tape holds them all.
        stream: Where to compute, a CPU.
    """
    _check(
        stream.library()
        .symbols()
        .strings_split_lines(
            text._input(), len(text), _input_slot(tape), _slot(count), stream.capabilities(), stream.handle()
        ),
        "sz_strings_split_lines",
    )


# endregion Tapes

# region Buffers


def strings_to_rows(
    strings: StringsView[_], rows: Span[mut=True, UInt8, _], width: Int, mut longest: Int, stream: Stream[_]
) raises Error:
    """Writes strings into rows of one width, padded with zeros or truncated. Calls `sz_strings_to_rows_best`.

    Args:
        strings: The strings.
        rows: Room for a row per string, back to back.
        width: The bytes of a row.
        longest: The length of the longest string, to retry with wider rows, in memory the device reaches.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for fewer rows than strings.
    """
    _require(_covers(len(rows), len(strings), width, width), "sz_strings_to_rows")
    var destination = _Rows(Int(rows.unsafe_ptr()), width, width)
    _check(
        stream.library()
        .symbols()
        .strings_to_rows(
            _input_slot(strings),
            None,
            len(strings),
            _input_slot(destination),
            _slot(longest),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_to_rows",
    )


def strings_join(
    columns: Span[StringsView[_], _],
    frames: Span[StringView[_], _],
    between: StringView[_],
    output: Span[mut=True, UInt8, _],
    stream: Stream[_],
) raises Error -> Int:
    """Writes columns row by row, like CSV lines or JSON records. Calls `sz_strings_join_best`.

    Row `r` is `frames[0]`, `columns[0][r]`, `frames[1]`, up to the last frame.

    Args:
        columns: The columns, each with as many strings.
        frames: What precedes, separates and follows the cells of a row, one more than the columns.
        between: What separates rows.
        output: Exactly the bytes the join takes, or empty to only measure them.
        stream: Where to compute, a CPU.

    Returns:
        The bytes the join takes.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the counts of columns, rows and frames contradict each other.
    """
    var rows = len(columns[0]) if len(columns) else 0
    var even = len(frames) == len(columns) + 1
    for column in columns:
        even = even and len(column) == rows
    _require(even, "sz_strings_join")
    var length = len(output)
    _check(
        stream.library()
        .symbols()
        .strings_join(
            _input(columns),
            len(columns),
            rows,
            _input(frames),
            StringView[ImmUntrackedOrigin](between.as_bytes().unsafe_origin_cast[ImmUntrackedOrigin]()),
            _optional_output(output),
            _slot(length),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_join",
    )
    return length


def strings_join(
    strings: StringsView[_], between: StringView[_], output: Span[mut=True, UInt8, _], stream: Stream[_]
) raises Error -> Int:
    """Joins strings like Python's `bytes.join`. Calls `sz_strings_join_best`.

    Args:
        strings: The strings.
        between: What separates them.
        output: Exactly the bytes the join takes, or empty to only measure them.
        stream: Where to compute, a CPU.

    Returns:
        The bytes the join takes.
    """
    var empty = StringView[ImmStaticOrigin]("")
    var frames = Array[StringView[ImmStaticOrigin], 2](fill=empty)
    var length = len(output)
    _check(
        stream.library()
        .symbols()
        .strings_join(
            _input_slot(strings),
            1,
            len(strings),
            _input_slot(frames),
            StringView[ImmUntrackedOrigin](between.as_bytes().unsafe_origin_cast[ImmUntrackedOrigin]()),
            _optional_output(output),
            _slot(length),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_strings_join",
    )
    return length


# endregion Buffers
