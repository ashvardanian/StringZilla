"""The vocabulary every family shares: capabilities, statuses, byte sets, and the views verbs read and write.

Views borrow through an origin, so the compiler keeps the viewed bytes alive until the call returns.
Pointers cross into C with an `Any` origin, as Mojo folds a read of a narrower one back to the value
stored before the call.

File: mojo/stringzilla/types.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.sys.info import size_of

# region Pointers

comptime CString = Pointer[Int8, ImmUntrackedOrigin]
"""A null-terminated string the library owns."""

comptime Input = Pointer[NoneType, ImmAnyOrigin]
"""Values C only reads."""

comptime Output = Pointer[NoneType, MutAnyOrigin]
"""Values C writes."""

comptime Size = Int
"""C's `sz_size_t`, signed here because every length in Mojo is, and of the same width and register."""

comptime StreamHandle = Int
"""The library's record of a stream by address, zero on the CPU."""


@inline(.always)
def _input[T: AnyType, origin: ImmOrigin, //](values: Span[T, origin]) -> Input:
    return values.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmAnyOrigin]()


@inline(.always)
def _output[T: AnyType, origin: MutOrigin, //](values: Span[T, origin]) -> Output:
    return values.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[MutAnyOrigin]()


@inline(.always)
def _optional_input[T: AnyType, origin: ImmOrigin, //](values: Span[T, origin]) -> Optional[Input]:
    """Null for an empty span, as C spells an argument left out."""
    if not len(values):
        return None
    return _input(values)


@inline(.always)
def _optional_output[T: AnyType, origin: MutOrigin, //](values: Span[T, origin]) -> Optional[Output]:
    """Null for an empty span, as C spells an argument left out."""
    if not len(values):
        return None
    return _output(values)


@inline(.always)
def _slot[T: AnyType, origin: MutOrigin, //](ref[origin] value: T) -> Pointer[T, MutAnyOrigin]:
    """A local C writes one value into."""
    return Pointer(to=value).unsafe_origin_cast[MutAnyOrigin]()


@inline(.always)
def _input_slot[T: AnyType, origin: ImmOrigin, //](ref[origin] value: T) -> Input:
    """One struct C reads."""
    return Pointer(to=value).unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmAnyOrigin]()


@inline(.always)
def _output_slot[T: AnyType, origin: MutOrigin, //](ref[origin] value: T) -> Output:
    """One struct C writes."""
    return _slot(value).unsafe_bitcast[NoneType]()


# endregion Pointers

# region Statuses


@fieldwise_init
struct Status(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What a call reports: `sz_status_t`, and three codes of the binding's own."""

    var code: c_int
    """The raw code, kept even when this build does not name it."""
    comptime SUCCESS = Self(0)
    """Finished on the CPU, or queued on a GPU stream."""
    comptime UNKNOWN = Self(-1)
    """A failure no other status describes, like a rewrite under a policy that leaves no cover."""
    comptime OUT_OF_MEMORY = Self(-10)
    """An allocation failed, or its size overflows."""
    comptime INVALID_UTF8 = Self(-12)
    """The input is not valid UTF-8, or an escaped string holds a malformed sequence."""
    comptime CONTAINS_DUPLICATES = Self(-13)
    """A collection of unique strings holds one twice."""
    comptime OVERFLOW_RISK = Self(-14)
    """The input is too large for the integers that index it."""
    comptime UNEXPECTED_DIMENSIONS = Self(-15)
    """Counts, lengths or strides contradict each other or the engine."""
    comptime MISSING_GPU = Self(-16)
    """No GPU of the vendor answers, or the build left the vendor out."""
    comptime DEVICE_CODE_MISMATCH = Self(-17)
    """Another capability built the engine, or the device code failed to run."""
    comptime DEVICE_MEMORY_MISMATCH = Self(-18)
    """Memory or a stream the device cannot use, or strings behind an accessor on a GPU."""
    comptime MISSING_KERNEL = Self(-19)
    """No capability in the stream's mask has the kernel, or the engine is empty."""
    comptime MISALIGNED = Self(-20)
    """A workspace breaks the alignment contract."""
    comptime MISSING_LIBRARY = Self(-22)
    """A dispatched verb was called in a build without the library."""
    comptime UNSUPPORTED = Self(-23)
    """The build's `STRINGZILLA_FAMILIES` leave the kernel out."""
    comptime AUTHENTICATION_FAILED = Self(-24)
    """The tag does not match the ciphertext it accompanies."""
    comptime INVALID_SYNTAX = Self(-25)
    """A pattern, path or document breaks its grammar."""
    comptime LIBRARY_MISSING = Self(-1001)
    """Nothing to `dlopen`."""
    comptime SYMBOL_MISSING = Self(-1002)
    """The library loaded but lacks a symbol the binding needs."""
    comptime VERSION_MISMATCH = Self(-1003)
    """The library loaded but is of another major version."""


@fieldwise_init
struct Error(Copyable, ImplicitlyCopyable, Writable):
    """Why a call failed, and the verb it was about."""

    var status: Status
    """Which class of failure it is."""
    var detail: StaticString
    """The verb or symbol it was about."""

    def write_to(self, mut writer: Some[Writer]):
        """Writes the status and the verb.

        Args:
            writer: The sink the message is appended to.
        """
        writer.write("StringZilla: ")
        match self.status:
            case == Status.UNKNOWN:
                writer.write("unknown failure")
            case == Status.OUT_OF_MEMORY:
                writer.write("out of memory")
            case == Status.INVALID_UTF8:
                writer.write("invalid UTF-8")
            case == Status.CONTAINS_DUPLICATES:
                writer.write("duplicate strings")
            case == Status.OVERFLOW_RISK:
                writer.write("input too large for its counters")
            case == Status.UNEXPECTED_DIMENSIONS:
                writer.write("unexpected dimensions")
            case == Status.MISSING_GPU:
                writer.write("missing GPU")
            case == Status.DEVICE_CODE_MISMATCH:
                writer.write("device code mismatch")
            case == Status.DEVICE_MEMORY_MISMATCH:
                writer.write("device memory mismatch")
            case == Status.MISSING_KERNEL:
                writer.write("missing kernel")
            case == Status.MISALIGNED:
                writer.write("misaligned workspace")
            case == Status.MISSING_LIBRARY:
                writer.write("header-only build")
            case == Status.UNSUPPORTED:
                writer.write("left out of this build")
            case == Status.AUTHENTICATION_FAILED:
                writer.write("authentication tag mismatch")
            case == Status.INVALID_SYNTAX:
                writer.write("invalid syntax")
            case == Status.LIBRARY_MISSING:
                writer.write("missing library")
            case == Status.SYMBOL_MISSING:
                writer.write("missing symbol")
            case == Status.VERSION_MISMATCH:
                writer.write("another major version")
            case _:
                writer.write("status ", self.status.code)
        writer.write(" [", self.detail, "]")


@inline(.always)
def _check(code: c_int, verb: StaticString) raises Error:
    if code != 0:
        raise Error(Status(code), verb)


@inline(.always)
def _require(holds: Bool, verb: StaticString) raises Error:
    """Refuses shapes that contradict each other, which C cannot see from pointers."""
    if not holds:
        raise Error(Status.UNEXPECTED_DIMENSIONS, verb)


@inline(.always)
def _covers(length: Size, count: Size, stride: Size, row: Size) -> Bool:
    """Whether `length` bytes hold `count` rows of `row` bytes, a stride apart, without a product that overflows."""
    return count == 0 or (row <= length and stride >= 0 and (stride == 0 or count - 1 <= (length - row) // stride))


# endregion Statuses

# region Capabilities


@fieldwise_init
struct Capability(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A mask of instruction sets and GPU generations: `sz_capability_t`."""

    var bits: UInt64
    """One bit per capability."""
    comptime ANY = Self(UInt64.max)
    """Every capability."""
    comptime CPUS = Self((1 << 48) - 1)
    """Every CPU capability."""
    comptime SERIAL = Self(1 << 0)
    """Serial (non-SIMD) fallback capability. Always available."""
    comptime WESTMERE = Self(1 << 1)
    """On x86, SSE4.2 with AES-NI, carry-less multiplication, BMI and LZCNT, as on Westmere."""
    comptime GOLDMONT = Self(1 << 2)
    """On x86, SSSE3 and SSE4.1 with the SHA extensions, as on Goldmont."""
    comptime HASWELL = Self(1 << 3)
    """On x86, AVX2 with FMA, BMI2, POPCNT, LZCNT and carry-less multiplication, as on Haswell."""
    comptime SKYLAKE = Self(1 << 4)
    """On x86, AVX-512 F, VL, BW and DQ with AES-NI, as on Skylake servers."""
    comptime ICELAKE = Self(1 << 5)
    """On x86, AVX-512 VBMI, VBMI2 and VNNI with VAES, VPCLMULQDQ and SHA, as on Ice Lake."""
    comptime NEON = Self(1 << 6)
    """Arm NEON, the Advanced SIMD of every Armv8.0-A core."""
    comptime NEONAES = Self(1 << 7)
    """Arm NEON with the AES instructions."""
    comptime NEONSHA = Self(1 << 8)
    """Arm NEON with the SHA2 instructions."""
    comptime SVE = Self(1 << 9)
    """Arm Scalable Vector Extension."""
    comptime SVE2 = Self(1 << 10)
    """Arm SVE2."""
    comptime SVE2AES = Self(1 << 11)
    """Arm SVE2 with its AES instructions."""
    comptime RVV = Self(1 << 12)
    """RISC-V Vector extension 1.0."""
    comptime RVVCRYPTO = Self(1 << 13)
    """RISC-V Vector Crypto: AES, SHA-2 and GHASH."""
    comptime V128 = Self(1 << 14)
    """WebAssembly 128-bit SIMD."""
    comptime V128RELAXED = Self(1 << 15)
    """WebAssembly Relaxed SIMD."""
    comptime LOONGSONASX = Self(1 << 16)
    """LoongArch LASX 256-bit SIMD."""
    comptime POWERVSX = Self(1 << 17)
    """IBM Power VSX at ISA 3.0, as on POWER9."""
    comptime CUDA = Self(1 << 48)
    """NVIDIA baseline, which runs on every CUDA device."""
    comptime AMPERE = Self(1 << 49)
    """NVIDIA GPUs from compute capability 8.0."""
    comptime HOPPER = Self(1 << 51)
    """NVIDIA GPUs from compute capability 9.0."""
    comptime BLACKWELL = Self(1 << 52)
    """NVIDIA GPUs from compute capability 10.0."""
    comptime ROCM = Self(1 << 56)
    """AMD baseline, which runs on every ROCm device."""
    comptime CDNA3 = Self(1 << 57)
    """AMD gfx942 on 64-lane wavefronts, as on MI300X and MI325X."""
    comptime CDNA4 = Self(1 << 58)
    """AMD gfx950, as on MI350X and MI355X."""
    comptime CDNA5 = Self(1 << 59)
    """AMD gfx1250 and gfx1251, as on MI450X and MI430X."""
    comptime METAL = Self(1 << 60)
    """Apple GPUs from family 7 on, as on M1."""

    def __or__(self, other: Self) -> Self:
        """Every capability of either mask.

        Args:
            other: The other mask.

        Returns:
            Their union.
        """
        return Self(self.bits | other.bits)

    def __and__(self, other: Self) -> Self:
        """The capabilities both masks hold.

        Args:
            other: The other mask.

        Returns:
            Their intersection.
        """
        return Self(self.bits & other.bits)

    def contains(self, other: Self) -> Bool:
        """Whether this mask holds every capability of `other`.

        Args:
            other: The capabilities to look for.

        Returns:
            True when none is missing.
        """
        return self.bits & other.bits == other.bits


# endregion Capabilities

# region Workspaces


@fieldwise_init
struct WorkspaceShape(Defaultable, Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How many bytes of one kind of memory a call takes: `sz_workspace_shape_t`."""

    var fastest_bytes: Size
    """The size to allocate by default; zero when the call takes none."""
    var smallest_bytes: Size
    """The least accepted; zero when a slower path runs without it."""
    var bytes_per_slot: Size
    """Bytes per additional unit of concurrent work, zero for a fixed size."""

    def __init__(out self):
        """A block no call takes."""
        self.fastest_bytes = 0
        self.smallest_bytes = 0
        self.bytes_per_slot = 0


@fieldwise_init
struct Workspace(Defaultable, Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The scratch or pack a call sizes, one shape per side of its stream: `sz_workspace_t`."""

    var host: WorkspaceShape
    """Pages the calling thread uses without waiting for the stream."""
    var device: WorkspaceShape
    """Memory where the stream computes, host pages on the CPU."""

    def __init__(out self):
        """A record no call has filled."""
        self.host = WorkspaceShape()
        self.device = WorkspaceShape()


# endregion Workspaces

# region Views


struct StringView[origin: ImmOrigin](ImplicitlyCopyable, Sized, TrivialRegisterPassable):
    """Borrowed bytes, laid out as `sz_string_view_t`. Verbs take one, and strings, literals and byte spans become one.

    Parameters:
        origin: Where the bytes live.
    """

    var _start: Pointer[UInt8, Self.origin]
    var _length: Size

    @implicit
    def __init__[
        mut: Bool, source: Origin[mut=mut], //
    ](out self: StringView[ImmOrigin(source)], bytes: Span[UInt8, source]):
        """Views bytes, valid UTF-8 or not.

        Args:
            bytes: The bytes.
        """
        self._start = bytes.unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmOrigin(source)]()
        self._length = len(bytes)

    @implicit
    def __init__[
        mut: Bool, source: Origin[mut=mut], //
    ](out self: StringView[ImmOrigin(source)], ref[source] bytes: List[UInt8]):
        """Views the bytes of a list.

        Args:
            bytes: The list.
        """
        self._start = bytes.unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmOrigin(source)]()
        self._length = len(bytes)

    @implicit
    def __init__[
        mut: Bool, source: Origin[mut=mut], //
    ](out self: StringView[ImmOrigin(source)], ref[source] text: String):
        """Views a string.

        Args:
            text: The string.
        """
        self._start = text.as_bytes().unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmOrigin(source)]()
        self._length = text.byte_length()

    @implicit
    def __init__(out self, text: StringSpan[Self.origin]):
        """Views a part of a string.

        Args:
            text: The part.
        """
        self._start = text.as_bytes().unsafe_ptr()
        self._length = text.byte_length()

    @implicit
    def __init__(out self: StringView[ImmStaticOrigin], text: StringLiteral):
        """Views a literal.

        Args:
            text: The literal.
        """
        self = StringView[ImmStaticOrigin](StaticString(text))

    @inline(.always)
    def __len__(self) -> Int:
        """The number of bytes, not of runes.

        Returns:
            The count.
        """
        return self._length

    @inline(.always)
    def as_bytes(self) -> Span[UInt8, Self.origin]:
        """The bytes.

        Returns:
            A span of the same memory.
        """
        return Span[UInt8, Self.origin](unsafe_ptr=self._start, length=self._length)

    @inline(.always)
    def _input(self) -> Input:
        return self._start.unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmAnyOrigin]()


@fieldwise_init
struct Byteset(Defaultable, Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A set of byte values, one bit each: `sz_byteset_t`."""

    var _words: SIMD[DType.uint64, 4]

    def __init__(out self):
        """A set without bytes."""
        self._words = 0

    def __init__(out self, bytes: StringView[_]):
        """A set of every byte of a string, like `Byteset("\\n")`.

        Args:
            bytes: The bytes, in any order and any number of times.
        """
        self = Self()
        for byte in bytes.as_bytes():
            self.add(byte)

    def add(mut self, byte: UInt8):
        """Adds one byte.

        Args:
            byte: The byte.
        """
        self._words[Int(byte >> 6)] |= UInt64(1) << UInt64(byte & 63)

    def __contains__(self, byte: UInt8) -> Bool:
        """Whether the set holds a byte.

        Args:
            byte: The byte.

        Returns:
            True when it does.
        """
        return (self._words[Int(byte >> 6)] >> UInt64(byte & 63)) & 1 == 1

    def inverted(self) -> Self:
        """The bytes this set lacks.

        Returns:
            Their set.
        """
        return Self(~self._words)


@fieldwise_init
struct Ordering(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which of two strings comes first: `sz_ordering_t`."""

    var code: c_int
    """The `sz_ordering_t` value."""
    comptime LESS = Self(-1)
    """The first string comes first."""
    comptime EQUAL = Self(0)
    """Neither does."""
    comptime GREATER = Self(1)
    """The second string comes first."""


@fieldwise_init
struct CaseSensitivity(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether case tells strings apart: `sz_case_sensitivity_t`."""

    var code: c_int
    """The `sz_case_sensitivity_t` value."""
    comptime CASED = Self(0)
    """Bytes match as written."""
    comptime UNCASED = Self(1)
    """Both sides are case-folded first."""


@fieldwise_init
struct Match(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Where an engine found something: `sz_match_t`."""

    var haystack_index: Size
    """The string it is in."""
    var needle_index: Size
    """The needle, pattern, group or path it belongs to."""
    var byte_offset: Size
    """Where it starts in that string."""
    var byte_length: Size
    """How long it is."""


# endregion Views

# region Collections

comptime StringsGet = def(
    Input, Pointer[Size, ImmAnyOrigin], Size, Pointer[StringView[ImmUntrackedOrigin], MutAnyOrigin]
) thin abi("C") -> None
"""`sz_strings_get_t`: writes the views of the strings at some indices. It never raises, as it runs under C."""


@fieldwise_init
struct StringsLayout(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How a collection holds its strings: `sz_strings_layout_t`."""

    var code: c_int
    """The `sz_strings_layout_t` value."""
    comptime U32_TAPE = Self(0)
    """Apache Arrow's `String`, with 32-bit offsets."""
    comptime U64_TAPE = Self(1)
    """Apache Arrow's `LargeString`, with 64-bit offsets."""
    comptime ACCESSOR = Self(2)
    """Strings found through a callback, which only the CPU can call."""

    @staticmethod
    def of[offset: DType]() -> Self:
        """The tape whose offsets are of a type, signed ones included, as Arrow writes them.

        Parameters:
            offset: A 32-bit or 64-bit integer type.

        Returns:
            The layout.
        """
        comptime assert offset.is_integral() and size_of[Scalar[offset]]() >= 4, "offsets take 32 or 64 bits"
        return Self.U32_TAPE if size_of[Scalar[offset]]() == 4 else Self.U64_TAPE


struct StringsView[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable, Sized, TrivialRegisterPassable):
    """A read-only collection of borrowed strings: `sz_strings_view_t`.

    Parameters:
        origin: Where the strings live.
    """

    var _layout: StringsLayout
    var _count: Size
    var _first: Int
    var _second: Pointer[NoneType, Self.origin]

    def __init__(
        out self,
        *,
        unsafe_data: Int,
        unsafe_offsets: Pointer[NoneType, Self.origin],
        layout: StringsLayout,
        count: Int,
    ):
        """Views a tape by address, as for device memory.

        Args:
            unsafe_data: The address of the bytes of every string, back to back.
            unsafe_offsets: Where each string starts, and where the last one ends.
            layout: The width of the offsets.
            count: The number of strings.
        """
        self._layout = layout
        self._count = count
        self._first = unsafe_data
        self._second = unsafe_offsets

    def __init__(out self, *, get: StringsGet, handle: Pointer[NoneType, Self.origin], count: Int):
        """Views strings behind an accessor.

        Args:
            get: Writes the views of the strings C asks for.
            handle: The state it reads.
            count: The number of strings.
        """
        self._layout = StringsLayout.ACCESSOR
        self._count = count
        self._first = Pointer(to=get).unsafe_bitcast[Int]()[]
        self._second = handle

    @staticmethod
    def of[
        offset: DType, data_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](data: Span[UInt8, data_origin], offsets: Span[Scalar[offset], offsets_origin]) raises Error -> StringsView[
        origin_of(data_origin, offsets_origin)
    ]:
        """Views an Apache Arrow tape, where string `i` spans `data[offsets[i]:offsets[i + 1]]`.

        Args:
            data: The bytes of every string.
            offsets: Where each string starts, and where the last one ends, in memory the host reads.

        Returns:
            The view.

        Raises:
            `UNEXPECTED_DIMENSIONS` for no offsets, or a first or last one outside the bytes.
        """
        _require(
            len(offsets) > 0 and 0 <= Int(offsets[0]) <= Int(offsets[len(offsets) - 1]) <= len(data), "StringsView.of"
        )
        comptime both = origin_of(data_origin, offsets_origin)
        return StringsView[both](
            unsafe_data=Int(data.unsafe_ptr()),
            unsafe_offsets=_input(offsets).unsafe_origin_cast[both](),
            layout=StringsLayout.of[offset](),
            count=len(offsets) - 1,
        )

    @staticmethod
    def of[
        text_origin: ImmOrigin, views_origin: ImmOrigin, //
    ](views: Span[StringView[text_origin], views_origin]) -> StringsView[origin_of(text_origin, views_origin)]:
        """Views an array of views, read on the CPU alone.

        Args:
            views: The strings.

        Returns:
            The view.
        """
        comptime both = origin_of(text_origin, views_origin)
        return StringsView[both](get=_get_view, handle=_input(views).unsafe_origin_cast[both](), count=len(views))

    @staticmethod
    def of[strings_origin: ImmOrigin, //](strings: Span[String, strings_origin]) -> StringsView[strings_origin]:
        """Views an array of strings, read on the CPU alone.

        Args:
            strings: The strings.

        Returns:
            The view.
        """
        return StringsView[strings_origin](
            get=_get_string, handle=_input(strings).unsafe_origin_cast[strings_origin](), count=len(strings)
        )

    def unsafe_origin_cast[target: ImmOrigin](self) -> StringsView[target]:
        """The same strings under another origin, as the columns of one `strings_join` share a type.

        Parameters:
            target: An origin that keeps the strings alive, like `origin_of(names, years)`.

        Returns:
            The view.
        """
        return Pointer(to=self).unsafe_bitcast[StringsView[target]]()[]

    @inline(.always)
    def __len__(self) -> Int:
        """The number of strings.

        Returns:
            The count.
        """
        return self._count

    def __getitem__(self, index: Int) -> Span[UInt8, Self.origin]:
        """The bytes of one string, where the host reads them.

        Args:
            index: Its position.

        Returns:
            A view of the same memory.
        """
        var position = index
        if self._layout == StringsLayout.ACCESSOR:
            var get = self._first
            var view = StringView[ImmUntrackedOrigin](Span[UInt8, ImmUntrackedOrigin]())
            Pointer(to=get).unsafe_bitcast[StringsGet]()[](
                self._second.unsafe_origin_cast[ImmAnyOrigin](), _slot(position), 1, _slot(view)
            )
            return view.as_bytes().unsafe_origin_cast[Self.origin]()
        var data = self._first
        var begin: Int
        var end: Int
        if self._layout == StringsLayout.U32_TAPE:
            var offsets = self._second.unsafe_bitcast[UInt32]()
            begin = Int(offsets[unsafe_offset=index])
            end = Int(offsets[unsafe_offset=index + 1])
        else:
            var offsets = self._second.unsafe_bitcast[UInt64]()
            begin = Int(offsets[unsafe_offset=index])
            end = Int(offsets[unsafe_offset=index + 1])
        return Span[UInt8, Self.origin](
            unsafe_ptr=Pointer(to=data).unsafe_bitcast[Pointer[UInt8, Self.origin]]()[].unsafe_offset(begin),
            length=end - begin,
        )


@fieldwise_init
struct StringsSpan[origin: MutOrigin = MutUntrackedOrigin](ImplicitlyCopyable, Sized, TrivialRegisterPassable):
    """A tape verbs write, over blocks of the caller's: `sz_strings_span_t`.

    Parameters:
        origin: Where the blocks live.
    """

    var _layout: StringsLayout
    var _count: Size
    var _payload_bytes: Size
    var _data: Int
    var _offsets: Pointer[NoneType, Self.origin]

    @staticmethod
    def of[
        offset: DType, data_origin: MutOrigin, offsets_origin: MutOrigin, //
    ](data: Span[UInt8, data_origin], offsets: Span[Scalar[offset], offsets_origin]) raises Error -> StringsSpan[
        origin_of(data_origin, offsets_origin)
    ]:
        """A tape with room for the bytes of `data` and one string less than `offsets` holds.

        Args:
            data: Where the bytes of the strings land.
            offsets: Where each string will start, and the last one end.

        Returns:
            The tape.

        Raises:
            `UNEXPECTED_DIMENSIONS` for no offsets.
        """
        _require(len(offsets) > 0, "StringsSpan.of")
        comptime both = origin_of(data_origin, offsets_origin)
        return StringsSpan[both](
            _layout=StringsLayout.of[offset](),
            _count=len(offsets) - 1,
            _payload_bytes=len(data),
            _data=Int(data.unsafe_ptr()),
            _offsets=_output(offsets).unsafe_origin_cast[both](),
        )

    @inline(.always)
    def __len__(self) -> Int:
        """The number of strings the offsets have room for.

        Returns:
            The count.
        """
        return self._count


def _get_view(
    handle: Input,
    indices: Pointer[Size, ImmAnyOrigin],
    count: Size,
    views: Pointer[StringView[ImmUntrackedOrigin], MutAnyOrigin],
) abi("C") -> None:
    var strings = handle.unsafe_bitcast[StringView[ImmUntrackedOrigin]]()
    for position in range(count):
        views[unsafe_offset=position] = strings[unsafe_offset=indices[unsafe_offset=position]]


def _get_string(
    handle: Input,
    indices: Pointer[Size, ImmAnyOrigin],
    count: Size,
    views: Pointer[StringView[ImmUntrackedOrigin], MutAnyOrigin],
) abi("C") -> None:
    var strings = handle.unsafe_bitcast[String]()
    for position in range(count):
        var bytes = strings[unsafe_offset=indices[unsafe_offset=position]].as_bytes()
        views[unsafe_offset=position] = StringView[ImmUntrackedOrigin](
            Span[UInt8, ImmUntrackedOrigin](
                unsafe_ptr=bytes.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](), length=len(bytes)
            )
        )


# endregion Collections
