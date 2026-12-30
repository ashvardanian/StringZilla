/**
 *  @file javascript/stringzilla-wasm.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief The API of `stringzilla.ts` over a WebAssembly module.
 *
 *  Bytes outside of the module's memory are copied into it once a call, and bytes already there,
 *  like the items of {@link Strings}, are not. Growing that memory leaves every earlier view of it
 *  stale, and a call given one throws. Serves both 32-bit modules and 64-bit ones.
 *
 *  @packageDocumentation
 */

import {
    EngineRuntime,
    LevenshteinSettings,
    LevenshteinVerbs,
    NgramsVerbs,
    RegexSettings,
    RegexVerbs,
    SubdocumentsSettings,
    SubdocumentsVerbs,
    SubstringsSettings,
    SubstringsVerbs,
    EngineArgument,
    PreparedEngine,
    sizeMax,
} from "./engines.js";
import {
    CapabilityName,
    DeviceKind,
    UTF8UncasedMatch,
    MissingKernelError,
    SizeArray as AnySizeArray,
    StringsTape,
    TapeOffsets,
    ThreadsStream,
    NormalFormValue,
    requireBytes,
    requireTape,
    writeTape,
} from "./types.js";

export { NormalForm } from "./types.js";
export type {
    CapabilityName,
    DeviceKind,
    UTF8UncasedMatch,
    MissingKernelError,
    TapeOffsets,
    NormalFormValue,
};

/** A pointer or an `sz_size_t`, as the C exports take them: a number in a 32-bit module and a
 *  BigInt in a 64-bit one. */
type WASMWord = number | bigint;

/** An instance of the Emscripten module `CMakeLists.txt` builds, which lists its exports. */
interface EmscriptenModule {
    wasmMemory: { buffer: ArrayBuffer };
    _malloc(bytes: number): number;
    _realloc(pointer: number, bytes: number): number;
    _free(pointer: number): void;
    [name: string]: any;
}

let Module: EmscriptenModule | undefined;

/** Bytes of a {@link WASMWord}, 4 or 8. */
let wordBytes = 4;

/** Two 8-byte slots on the heap for what a C function writes through pointers. */
let resultPointer = 0;

/** Segments per call of a segmenter, `sz_iterators_default_steps_k`. */
const segmentsPerBatch = 64;

/** Room on the heap for the lengths of one batch of segments. */
let lengthsPointer = 0;

/** The record on the heap that workspace queries write. */
let workspacePointer = 0;

let HEAPU8: Uint8Array<ArrayBuffer>;
let HEAP64: DataView;

/** Every buffer the heap ever had. A shared one stays readable after a growth, so only this list
 *  tells its views are stale. */
const heapBuffers = new WeakSet<ArrayBufferLike>();

/** Every CPU capability, `sz_cap_cpus_k`, which the library clamps to the ones this host runs. */
const cpus = (1n << 48n) - 1n;

const noBytes = new Uint8Array(0);

/** The initialized module, with the heap views current. */
function requireModule(): EmscriptenModule {
    if (!Module)
        throw new Error("WASM module not initialized. Call initWASM() first.");
    const { buffer } = Module.wasmMemory;
    if (HEAPU8?.buffer === buffer) return Module;
    heapBuffers.add(buffer);
    HEAPU8 = new Uint8Array(buffer);
    HEAP64 = new DataView(buffer);
    return Module;
}

/** Allocates heap memory, or throws. */
function allocate(bytes: number): number {
    // A 32-bit module would take the size modulo 2³², and its memory ends at 2 GB.
    const pointer =
        wordBytes === 4 && bytes > 0x7fffffff
            ? 0
            : requireModule()._malloc(bytes);
    if (!pointer)
        throw new RangeError(
            `Unable to allocate ${bytes} bytes of WASM memory`,
        );
    requireModule(); // Views the heap anew if it grew
    return pointer;
}

function toWord(value: number): WASMWord {
    return wordBytes === 8 ? BigInt(value) : value;
}

/** Reads the pointer or the `sz_size_t` at a heap offset. */
function readWord(pointer: number): number {
    return wordBytes === 8
        ? Number(HEAP64.getBigUint64(pointer, true))
        : HEAP64.getUint32(pointer, true);
}

/** Throws the `sz_status_name` text of a failed `status`. */
function checkStatus(status: number): void {
    if (status === 0) return;
    const start = Number(requireModule()._sz_status_name(status));
    const name = String.fromCharCode(
        ...HEAPU8.slice(start, HEAPU8.indexOf(0, start)),
    );
    const isMissingKernel = status === -19; // `sz_missing_kernel_k`
    throw isMissingKernel
        ? Object.assign(new Error(name), { code: "ERR_MISSING_KERNEL" })
        : new Error(name);
}

/** Calls the dispatch point `name` on the CPU, with its last two arguments added. */
function call(name: string, ...parameters: (WASMWord | bigint)[]): void {
    checkStatus(Module![name](...parameters, cpus, toWord(0)));
}

/** The heap offset of `bytes`, or -1 when they are not in the module's memory. */
function locate(bytes: Uint8Array | TapeOffsets | Float32Array): number {
    const { buffer } = bytes;
    requireModule();
    if (buffer === HEAPU8.buffer) return bytes.byteOffset;
    if (heapBuffers.has(buffer))
        throw new TypeError(
            "This view predates a growth of the WASM memory; take it again",
        );
    // Any other detached buffer also reads as empty, and only constructing a view tells.
    if (!buffer.byteLength) new Uint8Array(buffer);
    return -1;
}

/** Runs `body` over the heap offsets of both inputs and of an 8-byte aligned scratch, copying the
 *  inputs from outside the heap. It must not read the inputs, as the copy may leave them stale. */
function onHeap<Result>(
    first: Uint8Array,
    second: Uint8Array,
    scratchBytes: number,
    body: (first: number, second: number, scratch: number) => Result,
): Result {
    let firstPointer = locate(requireBytes(first));
    let secondPointer = locate(requireBytes(second));
    const firstCopied = firstPointer < 0 ? first.length : 0;
    const secondCopied = secondPointer < 0 ? second.length : 0;
    if (!(scratchBytes + firstCopied + secondCopied))
        return body(Math.max(firstPointer, 0), Math.max(secondPointer, 0), 0);

    const block = allocate(scratchBytes + firstCopied + secondCopied);
    try {
        if (firstPointer < 0)
            HEAPU8.set(first, (firstPointer = block + scratchBytes));
        if (secondPointer < 0)
            HEAPU8.set(
                second,
                (secondPointer = block + scratchBytes + firstCopied),
            );
        return body(firstPointer, secondPointer, block);
    } finally {
        Module!._free(block);
    }
}

/** Frees the heap blocks of collected owners. */
const blocks = new FinalizationRegistry<number>((pointer) =>
    Module!._free(pointer),
);

/** Keeps the owner of a heap block alive as long as a view of the block. */
const viewOwners = new WeakMap<Uint8Array | TapeOffsets, object>();

/** Whether `view` reads the module's memory without being one this package handed out. */
function isCut(view: Uint8Array | TapeOffsets): boolean {
    return locate(view) >= 0 && !viewOwners.has(view);
}

/** Throws unless the text at a heap offset is valid UTF-8. */
function requireUtf8(pointer: number, length: number): void {
    if (
        Number(
            Module!._sz_wasm_utf8_find_malformed(
                toWord(pointer),
                toWord(length),
            ),
        )
    )
        throw new Error("Input is not valid UTF-8");
}

/** Runs a C query writing one `sz_capability_t`. */
function queryCapabilities(name: string): bigint {
    const { [name]: query } = requireModule();
    checkStatus(query(toWord(resultPointer)));
    return HEAP64.getBigUint64(resultPointer, true);
}

/**
 *  Directs every call of this file to an instance of an Emscripten module. The `stringzilla/wasm`
 *  entries do it on import.
 *
 *  @param instance - What the factory a module file exports resolves to
 */
export function initWASM(instance: EmscriptenModule): void {
    Module = instance;
    wordBytes =
        typeof instance._sz_wasm_hash_state_bytes() === "bigint" ? 8 : 4;
    resultPointer = allocate(16);
    lengthsPointer = allocate(segmentsPerBatch * wordBytes);
    workspacePointer = allocate(Number(instance._sz_wasm_workspace_bytes()));
    SizeArray = wordBytes === 8 ? BigUint64Array : Uint32Array;

    const any = (1n << 64n) - 1n;
    const names: Record<string, bigint> = {};
    let gpus = 0n;
    const capacity = 256; // `STRINGZILLA_CAPABILITIES_NAME_CAPACITY`
    const namePointer = allocate(capacity);
    for (let bit = 1n; bit <= any; bit <<= 1n) {
        const length = Number(
            instance._sz_capabilities_name(
                bit,
                toWord(namePointer),
                toWord(capacity),
            ),
        );
        if (!length) continue;
        names[
            String.fromCharCode(
                ...HEAPU8.subarray(namePointer, namePointer + length),
            )
        ] = bit;
        if (bit > cpus) gpus |= bit;
    }
    instance._free(namePointer);
    Capability = Object.freeze({ ...names, cpus, gpus, any }) as Readonly<
        Record<CapabilityName, bigint>
    >;
}

/** Lowercase capability names, like `v128` or `cuda`, mapped to their `BigInt` bits, and the
 *  `cpus`, `gpus` and `any` groups to theirs. */
export let Capability: Readonly<Record<CapabilityName, bigint>>;

/** One device StringZilla knows. A WebAssembly module has only the host CPU: every GPU kind counts
 *  none, and the constructor refuses them. */
export class Device {
    /**
     *  @param kind - The runtime the device belongs to
     *  @param ordinal - The runtime's own index of the device, below {@link Device.countDevices}
     *  @throws Without a device of `kind`, or past the last one
     */
    constructor(
        readonly kind: DeviceKind,
        readonly ordinal: number = 0,
    ) {
        if (
            !Number.isInteger(ordinal) ||
            ordinal < 0 ||
            ordinal >= Device.countDevices(kind)
        )
            throw new RangeError(`No ${kind} device at ordinal ${ordinal}`);
    }

    /** The host CPU, which every build has. */
    static get cpu(): Device {
        return new Device("cpu", 0);
    }

    /** How many devices of `kind` the module sees: one CPU, and zero of every GPU kind. */
    static countDevices(kind: DeviceKind): number {
        if (!["cpu", "cuda", "rocm", "metal"].includes(kind))
            throw new TypeError(`Unknown device kind: ${kind}`);
        return kind === "cpu" ? 1 : 0;
    }

    /** The capabilities the engine validated this module with, as a bitmask. It validates a module
     *  whole, so they equal {@link capabilitiesCompiled}. */
    get capabilitiesDetected(): bigint {
        return queryCapabilities("_sz_capabilities_detected_cpu");
    }

    /** The capabilities compiled into this module, as a bitmask. */
    get capabilitiesCompiled(): bigint {
        return queryCapabilities("_sz_capabilities_compiled_cpu");
    }

    /** The capabilities every call runs: detected and compiled at once, as a bitmask. It always
     *  includes `Capability.serial`. */
    get capabilitiesEnabled(): bigint {
        return queryCapabilities("_sz_capabilities_enabled_cpu");
    }
}

/** An ordered collection of strings as one tape in the module's memory, which calls read there
 *  without a copy. */
export class Strings extends StringsTape {
    /** Heap offsets, or -1 once `dispose()` freed the block. */
    private bytesPointer: number;
    private offsetsPointer: number;

    private readonly bytesLength: number;
    private readonly offsetsLength: number;
    private readonly OffsetsArray: Uint32ArrayConstructor;

    /** The heap block the tape owns, or zero. */
    private block = 0;

    /** The views it reads in place, which keep their owners alive. */
    private readonly adopted: readonly (Uint8Array | TapeOffsets)[];

    /**
     *  Adopts a tape, like the `values` and `valueOffsets` of an Apache Arrow column. Whatever is
     *  outside of the module's memory is copied there once.
     *
     *  @param bytes - The bytes of every string, back to back
     *  @param offsets - Offsets into `bytes`, one per string and one past the end of the last
     */
    constructor(bytes: Uint8Array, offsets: TapeOffsets) {
        super();
        requireTape(bytes, offsets);
        // A view cut from one of ours keeps no block alive, so it's copied like a foreign one
        bytes = isCut(bytes) ? bytes.slice() : bytes;
        offsets = isCut(offsets) ? offsets.slice() : offsets;
        this.bytesPointer = locate(bytes);
        this.offsetsPointer = locate(offsets);
        this.bytesLength = bytes.length;
        this.offsetsLength = offsets.length;
        this.OffsetsArray = offsets.constructor as Uint32ArrayConstructor;
        this.adopted = [bytes, offsets].filter((view) => locate(view) >= 0);
        if (this.adopted.length === 2) return;

        const offsetsCopied = this.offsetsPointer < 0 ? offsets.byteLength : 0;
        const bytesCopied = this.bytesPointer < 0 ? bytes.length : 0;
        this.own(allocate(offsetsCopied + bytesCopied));
        if (this.offsetsPointer < 0) {
            HEAPU8.set(
                new Uint8Array(
                    offsets.buffer,
                    offsets.byteOffset,
                    offsetsCopied,
                ),
                this.block,
            );
            this.offsetsPointer = this.block;
        }
        if (this.bytesPointer < 0) {
            HEAPU8.set(bytes, this.block + offsetsCopied);
            this.bytesPointer = this.block + offsetsCopied;
        }
    }

    /**
     *  Copies every text once, encoding strings straight into the module's memory.
     *
     *  @param texts - JavaScript strings, or the bytes of ones already encoded
     *  @returns A tape of 32-bit offsets, or of 64-bit ones past 4 GB
     */
    static from(texts: Iterable<string | Uint8Array>): Strings {
        // Growing the heap would empty the views of it among the texts, so view them again after.
        const sources = Array.from(texts, (text) => {
            const pointer =
                typeof text === "string" ? -1 : locate(requireBytes(text));
            return pointer < 0
                ? { text, length: text.length }
                : { pointer, length: text.length };
        });
        // A UTF-16 code unit takes at most three bytes of UTF-8.
        const capacity = sources.reduce(
            (sum, { text, length }) =>
                sum + (typeof text === "string" ? 3 * length : length),
            0,
        );
        const OffsetsArray =
            capacity > 0xffffffff ? BigUint64Array : Uint32Array;
        const offsetsBytes =
            (sources.length + 1) * OffsetsArray.BYTES_PER_ELEMENT;
        let block = allocate(offsetsBytes + capacity);
        try {
            HEAPU8.fill(0, block, block + OffsetsArray.BYTES_PER_ELEMENT);
            const length = writeTape(
                sources.map(
                    ({ text, pointer, length }) =>
                        text ?? HEAPU8.subarray(pointer!, pointer! + length),
                ),
                HEAPU8.subarray(
                    block + offsetsBytes,
                    block + offsetsBytes + capacity,
                ),
                new OffsetsArray(HEAPU8.buffer, block, sources.length + 1),
            );
            block = Module!._realloc(block, offsetsBytes + length) || block;
            requireModule();
            const start = block + offsetsBytes;
            const bytes = HEAPU8.subarray(start, start + length);
            const offsets = new OffsetsArray(
                HEAPU8.buffer,
                block,
                sources.length + 1,
            );
            viewOwners.set(bytes, bytes).set(offsets, offsets);
            const strings = new Strings(bytes, offsets);
            strings.own(block);
            return strings;
        } catch (error) {
            Module!._free(block);
            throw error;
        }
    }

    private own(block: number): void {
        this.block = block;
        blocks.register(this, block, this);
    }

    /** Frees the tape's memory at once, instead of when it is collected; later reads throw. */
    dispose(): void {
        if (this.block) {
            blocks.unregister(this);
            Module!._free(this.block);
        }
        this.block = 0;
        this.bytesPointer = this.offsetsPointer = -1;
    }

    get bytes(): Uint8Array {
        const start = this.requirePointer(this.bytesPointer);
        const view = HEAPU8.subarray(start, start + this.bytesLength);
        viewOwners.set(view, this);
        return view;
    }

    get offsets(): TapeOffsets {
        const start = this.requirePointer(this.offsetsPointer);
        const view = new this.OffsetsArray(
            HEAPU8.buffer,
            start,
            this.offsetsLength,
        );
        viewOwners.set(view, this);
        return view;
    }

    at(index: number): Uint8Array {
        const view = super.at(index);
        viewOwners.set(view, this);
        return view;
    }

    private requirePointer(pointer: number): number {
        requireModule();
        if (pointer < 0) throw new Error("The strings are disposed");
        return pointer;
    }
}

/** Runs a dispatch point that takes a haystack and one operand, and returns where it matched. */
function position(
    name: string,
    haystack: Uint8Array,
    operand: Uint8Array,
    ...lengths: number[]
): number {
    const { length } = haystack;
    return onHeap(haystack, operand, 0, (haystackPointer, operandPointer) => {
        const operands = [toWord(operandPointer), ...lengths.map(toWord)];
        call(
            name,
            toWord(haystackPointer),
            toWord(length),
            ...operands,
            toWord(resultPointer),
        );
        const found = readWord(resultPointer);
        return found ? found - haystackPointer : -1;
    });
}

/**
 *  Searches for a short text in a long one.
 *
 *  @param haystack - Bytes to search in
 *  @param needle - Bytes to search for
 *  @returns Index of the first match, or -1 if not found
 */
export function find(haystack: Uint8Array, needle: Uint8Array): number {
    // An empty needle matches at the start, even of an empty haystack
    if (!needle.length) return onHeap(haystack, needle, 0, () => 0);
    return position("_sz_find_best", haystack, needle, needle.length);
}

/**
 *  Searches for the last occurrence of a short text in a long one.
 *
 *  @param haystack - Bytes to search in
 *  @param needle - Bytes to search for
 *  @returns Index of the last match, or -1 if not found
 */
export function rfind(haystack: Uint8Array, needle: Uint8Array): number {
    const { length } = haystack;
    if (!needle.length) return onHeap(haystack, needle, 0, () => length);
    return position("_sz_rfind_best", haystack, needle, needle.length);
}

/** One byte as the operand of a search, or throws past 255. */
function byteOperand(byte: number): Uint8Array {
    if (!Number.isInteger(byte) || byte < 0 || byte > 255)
        throw new RangeError("Expected a byte from 0 to 255");
    return Uint8Array.of(byte);
}

/**
 *  Finds the first occurrence of a byte value.
 *
 *  @param haystack - Bytes to search in
 *  @param byte - Byte value to search for, from 0 to 255
 *  @returns Index of the first match, or -1 if not found
 */
export function findByte(haystack: Uint8Array, byte: number): number {
    return position("_sz_find_byte_best", haystack, byteOperand(byte));
}

/**
 *  Finds the last occurrence of a byte value.
 *
 *  @param haystack - Bytes to search in
 *  @param byte - Byte value to search for, from 0 to 255
 *  @returns Index of the last match, or -1 if not found
 */
export function rfindByte(haystack: Uint8Array, byte: number): number {
    return position("_sz_rfind_byte_best", haystack, byteOperand(byte));
}

/** The `sz_byteset_t` of the allowed byte values, one bit each. */
function bytesetOperand(byteset: Uint8Array): Uint8Array {
    locate(requireBytes(byteset));
    const set = new Uint8Array(32);
    for (const byte of byteset) set[byte >> 3] |= 1 << (byte & 7);
    return set;
}

/**
 *  Finds the first occurrence of any byte of a set.
 *
 *  @param haystack - Bytes to search in
 *  @param byteset - The allowed byte values
 *  @returns Index of the first match, or -1 if not found
 */
export function findByteset(
    haystack: Uint8Array,
    byteset: Uint8Array,
): number {
    return position(
        "_sz_find_byteset_best",
        haystack,
        bytesetOperand(byteset),
    );
}

/**
 *  Finds the last occurrence of any byte of a set.
 *
 *  @param haystack - Bytes to search in
 *  @param byteset - The allowed byte values
 *  @returns Index of the last match, or -1 if not found
 */
export function rfindByteset(
    haystack: Uint8Array,
    byteset: Uint8Array,
): number {
    return position(
        "_sz_rfind_byteset_best",
        haystack,
        bytesetOperand(byteset),
    );
}

/**
 *  Counts occurrences of a short text in a long one.
 *
 *  @param haystack - Bytes to search in
 *  @param needle - Bytes to search for
 *  @param overlap - Whether to count overlapping matches
 *  @returns Number of matches; an empty needle matches `haystack.length + 1` times
 */
export function count(
    haystack: Uint8Array,
    needle: Uint8Array,
    overlap = false,
): number {
    const haystackLength = haystack.length;
    const needleLength = needle.length;
    return onHeap(haystack, needle, 0, (haystackPointer, needlePointer) => {
        if (!needleLength) return haystackLength + 1;
        const end = haystackPointer + haystackLength;
        const operands = [
            toWord(needlePointer),
            toWord(needleLength),
            toWord(resultPointer),
        ];
        for (let start = haystackPointer, matches = 0; ; ++matches) {
            call(
                "_sz_find_best",
                toWord(start),
                toWord(end - start),
                ...operands,
            );
            const found = readWord(resultPointer);
            if (!found) return matches;
            start = found + (overlap ? 1 : needleLength);
        }
    });
}

/**
 *  Compares two texts for equality.
 *
 *  @param first - First bytes to compare
 *  @param second - Second bytes to compare
 *  @returns Whether both hold the same bytes
 */
export function equal(first: Uint8Array, second: Uint8Array): boolean {
    const { length } = first;
    const isSameLength = length === second.length;
    return onHeap(first, second, 0, (firstPointer, secondPointer) => {
        if (!isSameLength || !length) return isSameLength;
        call(
            "_sz_equal_best",
            toWord(firstPointer),
            toWord(secondPointer),
            toWord(length),
            toWord(resultPointer),
        );
        return HEAP64.getInt32(resultPointer, true) !== 0;
    });
}

/**
 *  Compares two texts lexicographically.
 *
 *  @param first - First bytes to compare
 *  @param second - Second bytes to compare
 *  @returns -1 if `first` goes before `second`, 0 if they are equal, 1 if it goes after
 */
export function order(first: Uint8Array, second: Uint8Array): number {
    const firstLength = first.length;
    const secondLength = second.length;
    return onHeap(first, second, 0, (firstPointer, secondPointer) => {
        const operands = [
            toWord(secondPointer),
            toWord(secondLength),
            toWord(resultPointer),
        ];
        call(
            "_sz_order_best",
            toWord(firstPointer),
            toWord(firstLength),
            ...operands,
        );
        return HEAP64.getInt32(resultPointer, true);
    });
}

/** Runs a dispatch point that reads one text into the result slot. */
function measure(
    name: string,
    bytes: Uint8Array,
    ...parameters: bigint[]
): void {
    const { length } = bytes;
    onHeap(bytes, noBytes, 0, (pointer) =>
        call(
            name,
            toWord(pointer),
            toWord(length),
            ...parameters,
            toWord(resultPointer),
        ),
    );
}

/**
 *  Sums all byte values.
 *
 *  @param bytes - Bytes to sum
 *  @returns Sum of all byte values
 */
export function bytesum(bytes: Uint8Array): number {
    measure("_sz_bytesum_best", bytes);
    return Number(HEAP64.getBigUint64(resultPointer, true));
}

/** A hash seed as the C functions take it, or throws. */
function requireSeed(seed: number | bigint): bigint {
    const isInteger = typeof seed === "bigint" || Number.isInteger(seed);
    if (!isInteger || seed < 0 || seed >= 1n << 64n)
        throw new RangeError(
            "Seed must be a non-negative integer that fits in 64 bits",
        );
    return BigInt(seed);
}

/**
 *  Computes StringZilla's fast hash.
 *
 *  @param bytes - Bytes to hash
 *  @param seed - Optional seed, defaulting to 0
 *  @returns 64-bit hash value
 */
export function hash(bytes: Uint8Array, seed: number | bigint = 0n): bigint {
    measure("_sz_hash_best", bytes, requireSeed(seed));
    return HEAP64.getBigUint64(resultPointer, true);
}

/** Runs `body` over a copy of a C state on the heap and saves what it leaves there. A state lives
 *  in JavaScript memory between calls, so nothing has to free it. */
function withState(
    state: Uint8Array,
    bytes: Uint8Array,
    body: (state: WASMWord, bytes: WASMWord) => void,
): void {
    onHeap(bytes, noBytes, state.length, (pointer, _, scratch) => {
        HEAPU8.set(state, scratch);
        body(toWord(scratch), toWord(pointer));
        state.set(HEAPU8.subarray(scratch, scratch + state.length));
    });
}

/** Stateful hasher for data that arrives in chunks. */
export class Hasher {
    private readonly seed: bigint;
    private readonly state: Uint8Array;

    /** @param seed - Optional seed, a non-negative integer that fits in 64 bits, defaulting to 0 */
    constructor(seed: number | bigint = 0n) {
        this.seed = requireSeed(seed);
        this.state = new Uint8Array(
            Number(requireModule()._sz_wasm_hash_state_bytes()),
        );
        this.reset();
    }

    /**
     *  Hashes one more chunk.
     *
     *  @param bytes - Chunk to hash
     *  @returns This hasher, for chaining
     */
    update(bytes: Uint8Array): this {
        const { length } = bytes;
        withState(this.state, bytes, (state, chunk) =>
            call("_sz_hash_state_update_best", state, chunk, toWord(length)),
        );
        return this;
    }

    /** The 64-bit hash of every chunk so far. */
    digest(): bigint {
        withState(this.state, noBytes, (state) =>
            call("_sz_hash_state_digest_best", state, toWord(resultPointer)),
        );
        return HEAP64.getBigUint64(resultPointer, true);
    }

    /** Starts over with the seed the hasher was constructed with, returning this hasher. */
    reset(): this {
        withState(this.state, noBytes, (state) =>
            call("_sz_hash_state_init_best", state, this.seed),
        );
        return this;
    }
}

/**
 *  Computes the SHA-256 digest.
 *
 *  @param bytes - Bytes to hash
 *  @returns 32-byte SHA-256 digest
 */
export function sha256(bytes: Uint8Array): Uint8Array {
    return new SHA256().update(bytes).digest();
}

/** Stateful SHA-256 hasher for data that arrives in chunks. */
export class SHA256 {
    private readonly state: Uint8Array;

    constructor() {
        this.state = new Uint8Array(
            Number(requireModule()._sz_wasm_sha256_state_bytes()),
        );
        this.reset();
    }

    /**
     *  Hashes one more chunk.
     *
     *  @param bytes - Chunk to hash
     *  @returns This hasher, for chaining
     */
    update(bytes: Uint8Array): this {
        const { length } = bytes;
        withState(this.state, bytes, (state, chunk) =>
            call("_sz_sha256_state_update_best", state, chunk, toWord(length)),
        );
        return this;
    }

    /** The 32-byte SHA-256 digest of every chunk so far. */
    digest(): Uint8Array {
        return onHeap(
            noBytes,
            noBytes,
            this.state.length + 32,
            (_, __, scratch) => {
                const digest = scratch + this.state.length;
                HEAPU8.set(this.state, scratch);
                call(
                    "_sz_sha256_state_digest_best",
                    toWord(scratch),
                    toWord(digest),
                );
                return HEAPU8.slice(digest, digest + 32);
            },
        );
    }

    /** The SHA-256 digest of every chunk so far, as 64 lowercase hexadecimal digits. */
    hexdigest(): string {
        return Array.from(this.digest(), (byte) =>
            byte.toString(16).padStart(2, "0"),
        ).join("");
    }

    /** Starts over with no chunks hashed, returning this hasher. */
    reset(): this {
        withState(this.state, noBytes, (state) =>
            call("_sz_sha256_state_init_best", state),
        );
        return this;
    }
}

/** Runs a dispatch point that rewrites UTF-8 into at most `capacity` bytes, and copies them out. */
function rewrite(
    name: string,
    bytes: Uint8Array,
    capacity: number,
    validate: boolean,
    ...form: number[]
): Uint8Array {
    const { length } = bytes;
    return onHeap(bytes, noBytes, capacity, (source, _, target) => {
        if (validate) requireUtf8(source, length);
        if (!length) return new Uint8Array(0);
        const parameters = [
            toWord(length),
            ...form,
            toWord(target),
            toWord(resultPointer),
        ];
        call(name, toWord(source), ...parameters);
        return HEAPU8.slice(target, target + readWord(resultPointer));
    });
}

/**
 *  Applies full Unicode case folding to UTF-8.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param validate - If true, validates UTF-8 and throws on invalid input
 *  @returns Case-folded UTF-8, possibly longer than the input due to expansions
 */
export function utf8UncasedFold(
    bytes: Uint8Array,
    validate = false,
): Uint8Array {
    // Worst-case expansion is 3x. See `sz_utf8_uncased_fold_best` docs.
    return rewrite(
        "_sz_utf8_uncased_fold_best",
        bytes,
        3 * bytes.length,
        validate,
    );
}

/** Runs one uncased search for a needle prepared on the heap. */
function searchUncased(
    haystack: number,
    length: number,
    needle: number,
): UTF8UncasedMatch {
    const matchLength = resultPointer + 8;
    const results = [toWord(resultPointer), toWord(matchLength)];
    call(
        "_sz_utf8_uncased_search_best",
        toWord(haystack),
        toWord(length),
        toWord(needle),
        ...results,
    );
    const found = readWord(resultPointer);
    return found
        ? { offset: found - haystack, length: readWord(matchLength) }
        : { offset: -1, length: 0 };
}

/**
 *  Finds the first occurrence of `needle` in `haystack` under full Unicode case folding.
 *
 *  @param haystack - UTF-8 encoded haystack
 *  @param needle - UTF-8 encoded needle
 *  @param validate - If true, validates UTF-8 and throws on invalid input
 *  @returns The byte `offset` and the matched byte `length`; `offset` is -1 if not found
 */
export function utf8UncasedSearch(
    haystack: Uint8Array,
    needle: Uint8Array,
    validate = false,
): UTF8UncasedMatch {
    const haystackLength = haystack.length;
    const needleLength = needle.length;
    const preparedBytes = Number(
        requireModule()._sz_wasm_utf8_uncased_needle_bytes(),
    );
    return onHeap(
        haystack,
        needle,
        preparedBytes,
        (haystackPointer, needlePointer, prepared) => {
            if (validate) requireUtf8(haystackPointer, haystackLength);
            if (validate) requireUtf8(needlePointer, needleLength);
            const parameters = [
                toWord(needlePointer),
                toWord(needleLength),
                toWord(prepared),
            ];
            call("_sz_utf8_uncased_needle_init_best", ...parameters);
            return searchUncased(haystackPointer, haystackLength, prepared);
        },
    );
}

/** Uncased UTF-8 needle prepared once, over its own copy of the bytes, for repeated searches. */
export class UTF8UncasedNeedle {
    /** The prepared struct and the needle's bytes after it, or zero once disposed. */
    private block: number;

    /**
     *  @param needle - UTF-8 encoded needle
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     */
    constructor(needle: Uint8Array, validate = false) {
        const { length } = needle;
        const preparedBytes = Number(
            requireModule()._sz_wasm_utf8_uncased_needle_bytes(),
        );
        this.block = onHeap(needle, noBytes, 0, (source) => {
            if (validate) requireUtf8(source, length);
            const block = allocate(preparedBytes + length);
            const bytes = block + preparedBytes;
            HEAPU8.copyWithin(bytes, source, source + length);
            try {
                call(
                    "_sz_utf8_uncased_needle_init_best",
                    toWord(bytes),
                    toWord(length),
                    toWord(block),
                );
            } catch (error) {
                Module!._free(block);
                throw error;
            }
            return block;
        });
        blocks.register(this, this.block, this);
    }

    /**
     *  Finds the first occurrence of the needle in `haystack` under full Unicode case folding.
     *
     *  @param haystack - UTF-8 encoded haystack
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     *  @returns The byte `offset` and the matched byte `length`; `offset` is -1 if not found
     */
    searchIn(haystack: Uint8Array, validate = false): UTF8UncasedMatch {
        const { block } = this;
        if (!block) throw new Error("The needle is disposed");
        const { length } = haystack;
        return onHeap(haystack, noBytes, 0, (pointer) => {
            if (validate) requireUtf8(pointer, length);
            return searchUncased(pointer, length, block);
        });
    }

    /** Frees the needle's memory at once, instead of when it is collected; later searches throw. */
    dispose(): void {
        if (!this.block) return;
        blocks.unregister(this);
        Module!._free(this.block);
        this.block = 0;
    }
}

/**
 *  Counts the Unicode codepoints in UTF-8.
 *
 *  JavaScript strings are UTF-16, so `String.prototype.length` counts code units and disagrees with
 *  this for anything outside the Basic Multilingual Plane.
 *
 *  @param bytes - UTF-8 encoded input
 *  @returns Number of codepoints
 */
export function utf8Count(bytes: Uint8Array): number {
    measure("_sz_utf8_count_best", bytes);
    return readWord(resultPointer);
}

/**
 *  Resolves a codepoint index to a byte offset in UTF-8.
 *
 *  Every offset the other calls return is a byte offset, so this is the bridge between those and
 *  codepoint-indexed positions.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param index - Zero-based codepoint index
 *  @returns Byte offset of that codepoint, or -1 if there are fewer
 */
export function utf8Seek(bytes: Uint8Array, index: number): number {
    if (!Number.isSafeInteger(index) || index < 0)
        throw new RangeError("Codepoint index must be a non-negative integer");
    // There are never more codepoints than bytes, and a 32-bit module would wrap a larger index
    const { length } = bytes;
    return onHeap(bytes, noBytes, 0, (pointer) => {
        const parameters = [
            toWord(pointer),
            toWord(length),
            toWord(Math.min(index, length)),
        ];
        call("_sz_utf8_seek_best", ...parameters, toWord(resultPointer));
        const found = readWord(resultPointer);
        return found ? found - pointer : -1;
    });
}

/** Returns `form`, or throws unless it is a `NormalForm`. */
function requireForm(form: NormalFormValue): number {
    if (![0, 1, 2, 3].includes(form))
        throw new RangeError("Expected a NormalForm: NFD, NFC, NFKD or NFKC");
    return form;
}

/**
 *  Normalizes UTF-8 into a Unicode normal form.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param form - One of the `NormalForm` constants
 *  @param validate - If true, validates UTF-8 and throws on invalid input
 *  @returns Normalized UTF-8
 */
export function utf8Normalize(
    bytes: Uint8Array,
    form: NormalFormValue,
    validate = false,
): Uint8Array {
    const length = toWord(bytes.length);
    const capacity = Number(
        requireModule()._sz_wasm_utf8_normalize_target_capacity(
            length,
            requireForm(form),
        ),
    );
    return rewrite("_sz_utf8_normalize_best", bytes, capacity, validate, form);
}

/**
 *  Finds the first byte violating a Unicode normal form.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param form - One of the `NormalForm` constants
 *  @returns Byte index of the first violation, or -1 if already normalized
 */
export function utf8FindDenormalized(
    bytes: Uint8Array,
    form: NormalFormValue,
): number {
    const { length } = bytes;
    requireForm(form);
    return onHeap(bytes, noBytes, 0, (pointer) => {
        const parameters = [
            toWord(pointer),
            toWord(length),
            form,
            toWord(resultPointer),
        ];
        call("_sz_utf8_find_denormalized_best", ...parameters);
        const found = readWord(resultPointer);
        return found ? found - pointer : -1;
    });
}

/** Iterator over segments of UTF-8, as `subarray` views of the text it keeps alive. A text from
 *  outside the module's memory is copied there once, for as long as the iterator lives. */
abstract class UTF8Segments implements IterableIterator<Uint8Array> {
    /** The copied text on the heap, or zero for one read in place or already exhausted. */
    private block = 0;

    private readonly length: number;
    private cursor = 0;
    private batch: number[] = [];
    private batchIndex = 0;

    protected constructor(
        private readonly kernel: string,
        private readonly text: Uint8Array,
        validate: boolean,
    ) {
        this.length = text.length;
        const pointer = locate(requireBytes(text));
        if (pointer < 0 && this.length) {
            this.block = allocate(this.length);
            HEAPU8.set(text, this.block);
            blocks.register(this, this.block, this);
        }
        if (validate) requireUtf8(this.block || pointer, this.length);
    }

    /** The next segment, or `done` once the text is exhausted. */
    next(): IteratorResult<Uint8Array, undefined> {
        if (this.batchIndex === this.batch.length) {
            if (this.cursor === this.length) {
                this.dispose();
                return { done: true, value: undefined };
            }
            this.refill();
        }
        locate(this.text);
        if (this.text.length !== this.length)
            throw new TypeError("The text was resized while it was iterated");
        const start = this.cursor;
        this.cursor += this.batch[this.batchIndex++];
        return { done: false, value: this.text.subarray(start, this.cursor) };
    }

    private refill(): void {
        const start = (this.block || locate(this.text)) + this.cursor;
        const outputs = [
            toWord(lengthsPointer),
            toWord(segmentsPerBatch),
            toWord(resultPointer),
        ];
        call(
            this.kernel,
            toWord(start),
            toWord(this.length - this.cursor),
            ...outputs,
        );
        const count = readWord(resultPointer);
        this.batch = Array.from({ length: count }, (_, index) =>
            readWord(lengthsPointer + index * wordBytes),
        );
        this.batchIndex = 0;
    }

    /** This iterator, so it can be spread or used in `for...of` directly. */
    [Symbol.iterator](): this {
        return this;
    }

    /** Frees the copied text at once, instead of when the iterator is exhausted or collected. */
    dispose(): void {
        if (this.block) {
            blocks.unregister(this);
            Module!._free(this.block);
        }
        this.block = 0;
        this.cursor = this.length;
        this.batch = [];
        this.batchIndex = 0;
    }
}

/** Iterator over TR29 word segments: `for (const word of new UTF8Wordbreaks(text)) ...` */
export class UTF8Wordbreaks extends UTF8Segments {
    /**
     *  @param text - UTF-8 encoded input
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     */
    constructor(text: Uint8Array, validate = false) {
        super("_sz_utf8_wordbreaks_best", text, validate);
    }
}

/** Iterator over TR29 grapheme clusters, including multi-codepoint ZWJ emoji. */
export class UTF8Graphemes extends UTF8Segments {
    /**
     *  @param text - UTF-8 encoded input
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     */
    constructor(text: Uint8Array, validate = false) {
        super("_sz_utf8_graphemes_best", text, validate);
    }
}

/** Iterator over TR29 sentence segments. */
export class UTF8Sentences extends UTF8Segments {
    /**
     *  @param text - UTF-8 encoded input
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     */
    constructor(text: Uint8Array, validate = false) {
        super("_sz_utf8_sentences_best", text, validate);
    }
}

/** Iterator over UAX14 line-break opportunities. */
export class UTF8Linebreaks extends UTF8Segments {
    /**
     *  @param text - UTF-8 encoded input
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     */
    constructor(text: Uint8Array, validate = false) {
        super("_sz_utf8_linebreaks_best", text, validate);
    }
}

/** Where the engines run. A WASM module runs every call on the calling thread at any count. */
export class Stream extends ThreadsStream {
    /** A stream over the most threads a call may use, 0 standing for the one a module has. */
    static cpu(threads: number = 0): Stream {
        return new Stream(threads === 0 ? 1 : threads);
    }
}

/** The integers of the engines' outputs, `Uint32Array` in a 32-bit module and `BigUint64Array` in a
 *  64-bit one. */
export let SizeArray: Uint32ArrayConstructor | BigUint64ArrayConstructor;
export type SizeArray = AnySizeArray;

/** Runs `body` over the C form of every parameter, copying the arrays from outside the heap there
 *  and the `outputs` back. */
function withParameters<Result>(
    parameters: readonly EngineArgument[],
    outputs: readonly EngineArgument[],
    body: (words: (WASMWord | bigint)[]) => Result,
): Result {
    const viewBytes = Number(requireModule()._sz_wasm_strings_view_bytes());
    let scratchBytes = 0;
    const reserve = (bytes: number) => {
        const offset = scratchBytes;
        scratchBytes += Math.ceil(bytes / 8) * 8;
        return offset;
    };
    const copies: { array: Uint8Array; offset: number; isOutput: boolean }[] =
        [];
    const tapes: { offset: number; words: (WASMWord | number)[] }[] = [];

    // The scratch may grow the heap, so settle its offsets before and fill it after
    const writers = parameters.map(
        (parameter): ((block: number) => WASMWord | bigint) => {
            if (parameter === undefined) return () => toWord(0);
            if (typeof parameter === "number") return () => parameter;
            if (typeof parameter === "bigint") {
                if (wordBytes === 8) return () => parameter;
                const word = BigInt.asUintN(32, parameter);
                if (word !== parameter && parameter !== sizeMax)
                    throw new RangeError(
                        `${parameter} exceeds the 32-bit sizes of this module`,
                    );
                return () => Number(word);
            }
            if (parameter instanceof StringsTape) {
                const { bytes, offsets } = parameter;
                const pointers = [locate(bytes), locate(offsets)];
                if (Math.min(...pointers) < 0)
                    throw new TypeError("Expected a Strings of this module");
                const offset = reserve(viewBytes);
                const isLarge = offsets.BYTES_PER_ELEMENT === 8 ? 1 : 0;
                const [bytesWord, lengthWord, offsetsWord, countWord] = [
                    pointers[0],
                    bytes.length,
                    pointers[1],
                    offsets.length - 1,
                ].map(toWord);
                tapes.push({
                    offset,
                    words: [
                        bytesWord,
                        lengthWord,
                        offsetsWord,
                        countWord,
                        isLarge,
                    ],
                });
                return (block) => toWord(block + offset);
            }
            const pointer = locate(parameter);
            if (pointer >= 0) return () => toWord(pointer);
            const array = new Uint8Array(
                parameter.buffer,
                parameter.byteOffset,
                parameter.byteLength,
            );
            const offset = reserve(array.length);
            copies.push({
                array,
                offset,
                isOutput: outputs.includes(parameter),
            });
            return (block) => toWord(block + offset);
        },
    );

    const block = scratchBytes ? allocate(scratchBytes) : 0;
    try {
        for (const { array, offset } of copies)
            HEAPU8.set(array, block + offset);
        for (const { offset, words } of tapes)
            if (
                Module!._sz_wasm_strings_from_tape(
                    toWord(block + offset),
                    ...words,
                )
            )
                throw new RangeError(
                    "The offsets of the strings step back or leave their bytes",
                );
        const result = body(writers.map((write) => write(block)));
        requireModule();
        for (const { array, offset, isOutput } of copies)
            if (isOutput)
                array.set(
                    HEAPU8.subarray(
                        block + offset,
                        block + offset + array.length,
                    ),
                );
        return result;
    } finally {
        if (block) Module!._free(block);
    }
}

/** Calls a C function that may write two words for a verdict, and reads them back. */
function judge(
    name: string,
    words: (WASMWord | bigint)[],
    verdictWords: number,
    ...rest: (WASMWord | bigint)[]
) {
    requireModule();
    const pointers = [resultPointer, resultPointer + 8];
    for (const pointer of pointers) HEAP64.setBigUint64(pointer, 0n, true);
    // A verb with one word reports an overflow, one with two the malformed text first
    const verdicts = pointers.slice(2 - verdictWords).map(toWord);
    const status: number = Module![name](...words, ...verdicts, ...rest);
    requireModule();
    return {
        status,
        malformed: readWord(pointers[0]),
        overflow: readWord(pointers[1]),
    };
}

/** An engine on the heap, or a zero `pointer` once freed. */
interface EngineHandle {
    family: string;
    pointer: number;
}

function freeEngine({ family, pointer }: EngineHandle): void {
    Module![`_sz_${family}_engine_free`](toWord(pointer), toWord(0));
    Module!._free(pointer);
}

const engines = new FinalizationRegistry<EngineHandle>(freeEngine);

/** Frees an engine ahead of its collection. */
function releaseEngine(engine: PreparedEngine): void {
    const handle = engine.handle as EngineHandle;
    if (!handle.pointer) return;
    engines.unregister(engine);
    freeEngine(handle);
    handle.pointer = 0;
}

const engineRuntime: EngineRuntime = {
    get SizeArray() {
        requireModule();
        return SizeArray;
    },

    prepare(family, texts, settings) {
        const { [`_sz_wasm_${family}_engine_bytes`]: engineBytes } =
            requireModule();
        const pointer = allocate(Number(engineBytes()));
        const handle: EngineHandle = { family, pointer };
        try {
            const verdictWords =
                family === "regex" || family === "subdocuments" ? 1 : 0;
            const verdict = withParameters([texts, ...settings], [], (words) =>
                judge(
                    `_sz_${family}_engine_init`,
                    [toWord(pointer), ...words],
                    verdictWords,
                    toWord(0),
                    cpus,
                    toWord(0),
                ),
            );
            if (verdict.status) {
                Module!._free(pointer);
                // The one word an init writes is the malformed text
                return {
                    ...verdict,
                    malformed: verdict.overflow,
                    overflow: 0,
                    handle,
                    byteLength: 0,
                    capabilities: 0n,
                };
            }
            const byteLength = Number(
                Module![`_sz_wasm_${family}_engine_tables`](
                    toWord(pointer),
                    toWord(resultPointer),
                ),
            );
            const prepared = {
                ...verdict,
                handle,
                byteLength,
                capabilities: HEAP64.getBigUint64(resultPointer, true),
            };
            engines.register(prepared, { ...handle }, prepared);
            return prepared;
        } catch (error) {
            Module!._free(pointer);
            throw error;
        }
    },

    run({ handle }, verb, _threads, texts, parameters, outputs) {
        const { family, pointer } = handle as EngineHandle;
        if (!pointer) throw new Error("The engine is disposed");
        const snake = verb.replace(
            /[A-Z]/g,
            (letter) => `_${letter.toLowerCase()}`,
        );
        const { offsets, count } = texts;
        // Read before the scratch may grow the heap and empty this view
        const spannedBytes = Number(offsets[count]) - Number(offsets[0]);
        const verdictWords = {
            levenshtein: 0,
            ngrams: 0,
            substrings: 1,
            regex: 1,
            subdocuments: 2,
        }[family]!;
        const hasVerdict =
            verb !== "substringsContains" && verb !== "substringsBm25Scores";
        return withParameters([texts, ...parameters], outputs, (words) => {
            const isPerVerb = family === "levenshtein" || family === "ngrams";
            const slots = verb === "ngramsSketches" ? [words[1]] : [];
            // Distances alone schedule the whole batch; other verbs walk one text at a time
            const textsBytes =
                family === "levenshtein"
                    ? spannedBytes
                    : Number(Module!._sz_wasm_strings_longest(words[0]));
            const sizes = [
                toWord(count),
                toWord(textsBytes),
                ...slots,
                toWord(workspacePointer),
                toWord(0),
            ];
            checkStatus(
                Module![`_sz_${isPerVerb ? snake : family}_workspace`](
                    toWord(pointer),
                    ...sizes,
                ),
            );
            const bytes = Number(
                Module!._sz_wasm_workspace_fastest_bytes(
                    toWord(workspacePointer),
                ),
            );
            const alignment = 64; // `sz_default_alignment_k`
            const block = allocate(bytes + alignment);
            const workspace = Math.ceil(block / alignment) * alignment;
            const name =
                verb === "substringsBm25Scores"
                    ? "_sz_wasm_substrings_bm25_scores"
                    : `_sz_${snake}`;
            try {
                const scratch = [toWord(workspace), toWord(bytes), toWord(0)];
                return judge(
                    name,
                    [toWord(pointer), ...words],
                    hasVerdict ? verdictWords : 0,
                    ...scratch,
                );
            } finally {
                Module!._free(block);
            }
        });
    },

    checkStatus,
};

/** Edit distances from a batch of queries, prepared once, to any number of candidates. */
export class LevenshteinEngine extends LevenshteinVerbs {
    /**
     *  @param queries - Patterns every candidate is scored against
     */
    constructor(queries: Strings, settings: LevenshteinSettings = {}) {
        super(engineRuntime, queries, settings);
    }

    /** Frees the engine at once, instead of when it is collected; later calls throw. */
    dispose(): void {
        releaseEngine(this.prepared);
    }
}

/** N-gram overlaps with a batch of queries, and MinHash sketches of any texts. */
export class NgramsEngine extends NgramsVerbs {
    /**
     *  @param queries - Texts whose distinct N-grams fill the tables, none for an engine that
     *      only sketches
     *  @param widths - N-gram widths in bytes
     */
    constructor(queries: Strings, widths: readonly number[]) {
        super(engineRuntime, queries, widths);
    }

    /** Frees the engine at once, instead of when it is collected; later calls throw. */
    dispose(): void {
        releaseEngine(this.prepared);
    }
}

/** A vocabulary of needles found in one pass over each haystack. */
export class SubstringsEngine extends SubstringsVerbs {
    /**
     *  @param needles - The vocabulary, with no empty needle
     */
    constructor(needles: Strings, settings: SubstringsSettings = {}) {
        super(engineRuntime, needles, settings);
    }

    /** Frees the engine at once, instead of when it is collected; later calls throw. */
    dispose(): void {
        releaseEngine(this.prepared);
    }
}

/** A vocabulary of RE2 patterns, whose matches are leftmost first, the lower index winning ties. */
export class RegexEngine extends RegexVerbs {
    /**
     *  @param patterns - The vocabulary, a malformed one throwing a `SyntaxError` with its index
     */
    constructor(patterns: Strings, settings: RegexSettings = {}) {
        super(engineRuntime, patterns, settings);
    }

    /** Frees the engine at once, instead of when it is collected; later calls throw. */
    dispose(): void {
        releaseEngine(this.prepared);
    }
}

/** JSONPath or XPath queries, evaluated in one walk over each document. */
export class SubdocumentsEngine extends SubdocumentsVerbs {
    /**
     *  @param paths - RFC 9535 JSONPath queries, or for XML, XPath 1.0 location paths along
     *      forward axes
     */
    constructor(paths: Strings, settings: SubdocumentsSettings = {}) {
        super(engineRuntime, paths, settings);
    }

    /** Frees the engine at once, instead of when it is collected; later calls throw. */
    dispose(): void {
        releaseEngine(this.prepared);
    }
}
