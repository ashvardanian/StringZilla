"""Streams, which say where a verb runs, the allocators over them, and the memory verbs share with a device.

A verb on a GPU stream returns once its work is queued, so its operands must outlive that work. Mojo
destroys a value after its last use, and a `Vector` over a stream's allocator is safe to destroy then,
as it is freed in the order of that stream.

File: mojo/stringzilla/devices.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int, external_call
from std.memory import ArcPointer, stack_allocation
from std.sys.info import size_of

from stringzilla.library import Library
from stringzilla.types import (
    Capabilities,
    Error,
    Output,
    Size,
    Status,
    StreamHandle,
    StringsLayout,
    StringsSpan,
    StringsView,
    _check,
    _input,
    _output,
    _require,
    _slot,
)

# region Signatures

comptime CountDevices = def(Pointer[Size, MutAnyOrigin]) thin abi("C") -> c_int
"""`sz_count_devices_*`."""

comptime DeviceCapabilities = def(Size, Pointer[Capabilities, MutAnyOrigin]) thin abi("C") -> c_int
"""`sz_capabilities_enabled_*` of a GPU vendor, by the device's ordinal."""

comptime HostCapabilities = def(Pointer[Capabilities, MutAnyOrigin]) thin abi("C") -> c_int
"""`sz_capabilities_enabled_cpu` and its twins."""

comptime StreamInit = def(Size, Pointer[StreamHandle, MutAnyOrigin]) thin abi("C") -> c_int
"""`sz_stream_init_*`."""

comptime StreamAdopt = def(Size, Int, Pointer[StreamHandle, MutAnyOrigin]) thin abi("C") -> c_int
"""`sz_stream_adopt_*`: the vendor's own stream, and the library's record of it."""

comptime StreamFree = def(StreamHandle) thin abi("C") -> None
"""`sz_stream_free_*`."""

comptime StreamSynchronize = def(Capabilities, StreamHandle) thin abi("C") -> c_int
"""`sz_stream_synchronize_best`."""

comptime ConfigureThread = def(Capabilities) thin abi("C") -> c_int
"""`sz_configure_thread_cpu`."""

comptime Allocate = def(Size, Int, StreamHandle) thin abi("C") -> Optional[Pointer[UInt8, MutUntrackedOrigin]]
"""`sz_allocate_t`: the bytes, the allocator's own handle, and the stream."""

comptime Free = def(Pointer[UInt8, MutUntrackedOrigin], Size, Int, StreamHandle) thin abi("C") -> None
"""`sz_free_t`."""

comptime AllocatorInit = def(Pointer[AllocatorCallbacks, MutAnyOrigin], Capabilities) thin abi("C") -> c_int
"""`sz_allocator_init_{device,pinned,unified}_best`."""

comptime MemoryCopy = def(Output, Pointer[NoneType, ImmAnyOrigin], Size, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""`sz_memory_copy_best`: the target, the source, and their bytes."""

# endregion Signatures

# region Streams


@fieldwise_init
struct _Queue[vendor: Capabilities](Movable):
    """One vendor stream, shared by a `Stream` and its allocators, as Mojo may destroy a borrowed `Stream` first."""

    var library: Library
    var handle: StreamHandle
    var free: Optional[StreamFree]
    """What frees the library's record of the stream, or `None` for the CPU."""

    def __deinit__(deinit self):
        """Frees what the library opened."""
        if self.free:
            self.free.value()(self.handle)


@fieldwise_init
struct Stream[vendor: Capabilities](Movable):
    """Where a verb runs: this thread, or a queue of one GPU, with the capabilities it may use.

    Parameters:
        vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.
    """

    var _library: Library
    var _capabilities: Capabilities
    var _queue: ArcPointer[_Queue[Self.vendor]]

    def __init__(
        out self, library: Library, ordinal: Int = 0, *, capabilities: Capabilities = Capabilities.ANY
    ) raises Error:
        """Creates a stream of one device.

        Args:
            library: The library whose kernels run.
            ordinal: The device, as its vendor numbers them; zero on the CPU.
            capabilities: The ones to pick kernels from, among those the device enables.

        Raises:
            `MISSING_GPU` when no such device answers.
        """
        self._library = library
        self._capabilities = library.capabilities_enabled[Self.vendor](ordinal) & capabilities
        var handle: StreamHandle = 0
        var free: Optional[StreamFree] = None
        ref symbols = library.symbols()
        comptime if Self.vendor == Capabilities.CUDA:
            _check(symbols.stream_init_cuda(ordinal, _slot(handle)), "sz_stream_init_cuda")
            free = symbols.stream_free_cuda
        elif Self.vendor == Capabilities.ROCM:
            _check(symbols.stream_init_rocm(ordinal, _slot(handle)), "sz_stream_init_rocm")
            free = symbols.stream_free_rocm
        elif Self.vendor == Capabilities.METAL:
            _check(symbols.stream_init_metal(ordinal, _slot(handle)), "sz_stream_init_metal")
            free = symbols.stream_free_metal
        self._queue = ArcPointer(_Queue[Self.vendor](library, handle, free))

    @staticmethod
    def adopt(library: Library, ordinal: Int, unsafe_vendor_stream: Int) raises Error -> Self:
        """Wraps a GPU stream another library made, which stays its owner's and must outlive this one. Calls `sz_stream_adopt_*`.

        Args:
            library: The library whose kernels run.
            ordinal: The device the stream belongs to, as its vendor numbers them.
            unsafe_vendor_stream: A `cudaStream_t`, a `hipStream_t` or a Metal command queue, 0 for the default one.

        Returns:
            A stream with everything the device enables.

        Raises:
            `MISSING_GPU` when no such device answers, or whatever its runtime refuses.
        """
        comptime assert Self.vendor != Capabilities.CPUS, "the CPU has no streams to adopt"
        var capabilities = library.capabilities_enabled[Self.vendor](ordinal)
        var handle: StreamHandle = 0
        var free: Optional[StreamFree] = None
        ref symbols = library.symbols()
        comptime if Self.vendor == Capabilities.CUDA:
            _check(symbols.stream_adopt_cuda(ordinal, unsafe_vendor_stream, _slot(handle)), "sz_stream_adopt_cuda")
            free = symbols.stream_free_cuda
        elif Self.vendor == Capabilities.ROCM:
            _check(symbols.stream_adopt_rocm(ordinal, unsafe_vendor_stream, _slot(handle)), "sz_stream_adopt_rocm")
            free = symbols.stream_free_rocm
        elif Self.vendor == Capabilities.METAL:
            _check(symbols.stream_adopt_metal(ordinal, unsafe_vendor_stream, _slot(handle)), "sz_stream_adopt_metal")
            free = symbols.stream_free_metal
        return Self(library, capabilities, ArcPointer(_Queue[Self.vendor](library, handle, free)))

    @inline(.always)
    def library(self) -> ref[origin_of(self._library)] Library:
        """The library whose kernels run.

        Returns:
            A reference into this stream.
        """
        return self._library

    @inline(.always)
    def capabilities(self) -> Capabilities:
        """The capabilities kernels are picked from.

        Returns:
            The mask every call passes.
        """
        return self._capabilities

    @inline(.always)
    def handle(self) -> StreamHandle:
        """The library's record of the stream, as C takes it.

        Returns:
            Its address, zero on the CPU.
        """
        return self._queue[].handle

    def synchronize(self) raises Error:
        """Waits for everything queued, and reports what failed since. Calls `sz_stream_synchronize_best`."""
        _check(
            self._library.symbols().stream_synchronize(Self.vendor, self._queue[].handle),
            "sz_stream_synchronize_best",
        )

    def configure_thread(self) raises Error:
        """Prepares the calling thread for this stream's kernels, once per thread. Calls `sz_configure_thread_cpu`.

        No capability needs anything today.
        """
        _check(self._library.symbols().configure_thread(self._capabilities), "sz_configure_thread_cpu")


comptime CPUStream = Stream[Capabilities.CPUS]
"""This thread, where every verb finishes before it returns."""
comptime CUDAStream = Stream[Capabilities.CUDA]
"""A `cudaStream_t`."""
comptime HIPStream = Stream[Capabilities.ROCM]
"""A `hipStream_t`."""
comptime MetalStream = Stream[Capabilities.METAL]
"""A Metal command queue."""

# endregion Streams

# region Allocators


@fieldwise_init
struct AllocatorCallbacks(ImplicitlyCopyable, TrivialRegisterPassable):
    """`sz_allocator_t`, as `sz_allocator_init_*` fills it."""

    var allocate: Allocate
    """Allocates on a stream."""
    var reallocate: Int
    """Resizes a block, by address, zero where the allocator only makes new ones."""
    var free: Free
    """Frees in the order of a stream."""
    var handle: Int
    """The callbacks' own state."""


trait Allocator(Deinitable, Movable):
    """Where a `Vector` or a pack keeps its bytes."""

    comptime vendor: Capabilities
    """Whose streams reach the memory."""
    comptime host_accessible: Bool
    """Whether Mojo may read and write it."""

    def allocate(self, bytes: Int) raises Error -> Pointer[UInt8, MutUntrackedOrigin]:
        """Allocates at C's default alignment or better.

        Args:
            bytes: The size, never zero.

        Returns:
            Uninitialized memory.
        """
        ...

    def free(self, pointer: Pointer[UInt8, MutUntrackedOrigin], bytes: Int):
        """Frees what `allocate` returned.

        Args:
            pointer: The memory.
            bytes: The size it was allocated with.
        """
        ...


struct HeapAllocator(Allocator, Defaultable, ImplicitlyCopyable):
    """Host memory for CPU streams."""

    comptime vendor = Capabilities.CPUS
    comptime host_accessible = True

    def __init__(out self):
        """An allocator without state."""
        pass

    def allocate(self, bytes: Int) raises Error -> Pointer[UInt8, MutUntrackedOrigin]:
        """Allocates on the largest default alignment of any platform.

        Args:
            bytes: The size.

        Returns:
            Uninitialized memory.
        """
        var pointer: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None
        var code = external_call["posix_memalign", c_int](_slot(pointer), 256, bytes)
        if code != 0 or not pointer:
            raise Error(Status.OUT_OF_MEMORY, "HeapAllocator.allocate")
        return pointer.value()

    def free(self, pointer: Pointer[UInt8, MutUntrackedOrigin], bytes: Int):
        """Frees what `allocate` returned.

        Args:
            pointer: The memory.
            bytes: Unused, as the heap knows it.
        """
        external_call["free", NoneType](pointer)


@fieldwise_init
struct _MemoryKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which side of a device the memory of a `_StreamAllocator` is on."""

    var code: Int
    """A code of the binding's own."""
    comptime DEVICE = Self(0)
    """Memory only the device reads and writes."""
    comptime PINNED = Self(1)
    """Page-locked host memory the device reaches."""
    comptime UNIFIED = Self(2)
    """Memory migrating between both."""


struct _StreamAllocator[stream_vendor: Capabilities, kind: _MemoryKind](Allocator, ImplicitlyCopyable):
    """Memory of one stream's device, allocated and freed in the order of that stream.

    Parameters:
        stream_vendor: The vendor of the stream.
        kind: Which side of the device the memory is on.
    """

    comptime vendor = Self.stream_vendor
    comptime host_accessible = Self.kind != _MemoryKind.DEVICE or Self.stream_vendor == Capabilities.CPUS

    var _queue: ArcPointer[_Queue[Self.stream_vendor]]
    var _callbacks: AllocatorCallbacks

    def __init__(out self, stream: Stream[Self.stream_vendor]) raises Error:
        """Shares a stream, which lives until its last allocation is freed. Calls `sz_allocator_init_device_best` or its pinned and unified twins.

        Args:
            stream: Where the memory is reached, and in whose order it is freed.

        Raises:
            `MISSING_GPU` when the build left the vendor out.
        """
        ref symbols = stream.library().symbols()
        self._queue = stream._queue
        var slot = stack_allocation[1, AllocatorCallbacks]()
        var callbacks = slot.unsafe_origin_cast[MutAnyOrigin]()
        comptime if Self.kind == _MemoryKind.DEVICE:
            _check(symbols.allocator_init_device(callbacks, Self.vendor), "sz_allocator_init_device_best")
        elif Self.kind == _MemoryKind.PINNED:
            _check(symbols.allocator_init_pinned(callbacks, Self.vendor), "sz_allocator_init_pinned_best")
        else:
            _check(symbols.allocator_init_unified(callbacks, Self.vendor), "sz_allocator_init_unified_best")
        self._callbacks = callbacks[]

    def allocate(self, bytes: Int) raises Error -> Pointer[UInt8, MutUntrackedOrigin]:
        """Allocates in the order of the stream.

        Args:
            bytes: The size.

        Returns:
            Uninitialized memory.
        """
        guard case .some(pointer) = self._callbacks.allocate(bytes, self._callbacks.handle, self._queue[].handle) else:
            raise Error(Status.OUT_OF_MEMORY, "_StreamAllocator.allocate")
        return pointer

    def free(self, pointer: Pointer[UInt8, MutUntrackedOrigin], bytes: Int):
        """Frees after the work already queued on the stream.

        Args:
            pointer: The memory.
            bytes: The size it was allocated with.
        """
        self._callbacks.free(pointer, bytes, self._callbacks.handle, self._queue[].handle)


comptime CUDADeviceAllocator = _StreamAllocator[Capabilities.CUDA, _MemoryKind.DEVICE]
"""Device memory from CUDA's pool."""
comptime CUDAPinnedAllocator = _StreamAllocator[Capabilities.CUDA, _MemoryKind.PINNED]
"""Page-locked host memory CUDA reaches."""
comptime CUDAUnifiedAllocator = _StreamAllocator[Capabilities.CUDA, _MemoryKind.UNIFIED]
"""Unified memory of CUDA."""
comptime HIPDeviceAllocator = _StreamAllocator[Capabilities.ROCM, _MemoryKind.DEVICE]
"""Device memory from ROCm's pool."""
comptime HIPPinnedAllocator = _StreamAllocator[Capabilities.ROCM, _MemoryKind.PINNED]
"""Page-locked host memory ROCm reaches."""
comptime HIPUnifiedAllocator = _StreamAllocator[Capabilities.ROCM, _MemoryKind.UNIFIED]
"""Unified memory of ROCm."""
comptime MetalDeviceAllocator = _StreamAllocator[Capabilities.METAL, _MemoryKind.DEVICE]
"""Buffers of a Metal device."""
comptime MetalPinnedAllocator = _StreamAllocator[Capabilities.METAL, _MemoryKind.PINNED]
"""Shared buffers of a Metal device."""
comptime MetalUnifiedAllocator = _StreamAllocator[Capabilities.METAL, _MemoryKind.UNIFIED]
"""Shared buffers of a Metal device."""

# endregion Allocators

# region Memory


struct Vector[dtype: DType, A: Allocator](Movable, Sized):
    """Elements owned through an allocator, uninitialized until a verb or the caller writes them.

    Parameters:
        dtype: The type of the elements.
        A: Where they live.
    """

    var _allocator: Self.A
    var _pointer: Optional[Pointer[UInt8, MutUntrackedOrigin]]
    var _count: Int

    def __init__(out self, var allocator: Self.A):
        """An empty vector.

        Args:
            allocator: Where later elements live.
        """
        self._allocator = allocator^
        self._pointer = None
        self._count = 0

    def __init__(out self, var allocator: Self.A, count: Int) raises Error:
        """A vector of uninitialized elements.

        Args:
            allocator: Where they live.
            count: How many.
        """
        self = Self(allocator^)
        self.resize_uninitialized(count)

    def __deinit__(deinit self):
        """Frees the elements, in the order of the allocator's stream."""
        if self._pointer:
            self._allocator.free(self._pointer.value(), self._count * size_of[Scalar[Self.dtype]]())

    def __len__(self) -> Int:
        """The number of elements.

        Returns:
            The count.
        """
        return self._count

    def resize_uninitialized(mut self, count: Int) raises Error:
        """Replaces the elements with `count` uninitialized ones, keeping the memory when the count is the same.

        Args:
            count: How many.
        """
        if count == self._count:
            return
        var pointer: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None
        if count:
            pointer = self._allocator.allocate(count * size_of[Scalar[Self.dtype]]())
        if self._pointer:
            self._allocator.free(self._pointer.value(), self._count * size_of[Scalar[Self.dtype]]())
        self._pointer = pointer
        self._count = count

    def span(ref self) -> Span[Scalar[Self.dtype], origin_of(self)]:
        """The elements, where Mojo may read and write them.

        Returns:
            A view, which refuses to compile over device memory.
        """
        comptime assert Self.A.host_accessible, "the host cannot read device memory; pass `device_span` to a verb"
        return self.device_span()

    def device_span(ref self) -> Span[Scalar[Self.dtype], origin_of(self)]:
        """The elements by address, for a verb on a stream that reaches them. Reading it here may fault.

        Returns:
            A view of the same memory.
        """
        var pointer = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
        if self._pointer:
            pointer = self._pointer.value()
        return Span[Scalar[Self.dtype], origin_of(self)](
            unsafe_ptr=pointer.unsafe_bitcast[Scalar[Self.dtype]]()
            .unsafe_mut_cast[origin_of(self).mut]()
            .unsafe_origin_cast[origin_of(self)](),
            length=self._count,
        )


def copy[
    vendor: Capabilities, T: TrivialRegisterPassable, target_origin: MutOrigin, source_origin: ImmOrigin, //
](target: Span[T, target_origin], source: Span[T, source_origin], stream: Stream[vendor]) raises Error:
    """Copies between any two sides of a device. Calls `sz_memory_copy_best`.

    Args:
        target: Where the elements land.
        source: As many elements.
        stream: Where the copy is queued.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    _require(len(target) == len(source), "sz_memory_copy")
    _check(
        stream.library()
        .symbols()
        .memory_copy(_output(target), _input(source), len(source) * size_of[T](), vendor, stream.handle()),
        "sz_memory_copy",
    )


struct Strings[offset: DType, A: Allocator & ImplicitlyCopyable](Movable, Sized):
    """A tape owned through an allocator, uninitialized until a verb writes it.

    Parameters:
        offset: `DType.uint32` or `DType.uint64`, or signed ones, as Apache Arrow names them.
        A: Where the bytes and the offsets live.
    """

    var _data: Vector[DType.uint8, Self.A]
    var _offsets: Vector[Self.offset, Self.A]

    def __init__(out self, allocator: Self.A, count: Int, payload_bytes: Int) raises Error:
        """A tape with room for some strings.

        Args:
            allocator: Where it lives.
            count: How many strings.
            payload_bytes: How many bytes they may hold together.
        """
        self._data = Vector[DType.uint8, Self.A](allocator, payload_bytes)
        self._offsets = Vector[Self.offset, Self.A](allocator, count + 1)

    def __len__(self) -> Int:
        """The number of strings it has room for.

        Returns:
            The count.
        """
        return len(self._offsets) - 1

    def span(mut self) raises Error -> StringsSpan[origin_of(self._data, self._offsets)]:
        """The tape, for a verb to write.

        Returns:
            A view of the same memory.
        """
        return StringsSpan.of(self._data.device_span(), self._offsets.device_span())

    def view(self) -> StringsView[origin_of(self._data, self._offsets)]:
        """The strings, once a verb wrote them all.

        Returns:
            A view of the same memory.
        """
        comptime both = origin_of(self._data, self._offsets)
        return StringsView[both](
            unsafe_data=Int(self._data.device_span().unsafe_ptr()),
            unsafe_offsets=_input(self._offsets.device_span()).unsafe_origin_cast[both](),
            layout=StringsLayout.of[Self.offset](),
            count=len(self),
        )


# endregion Memory
