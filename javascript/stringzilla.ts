/**
 *  @file javascript/stringzilla.ts
 *  @author Ash Vardanian
 *  @date September 18, 2023
 *  @brief The native package: StringZilla over its Node-API addon.
 *
 *  Every call reads its bytes, any `Uint8Array` or `Buffer`, without a copy.
 *
 *  @example
 *  ```ts
 *  import { find, Strings } from "stringzilla";
 *
 *  find(Buffer.from("hello world"), Buffer.from("world")); // 6
 *  Strings.from(["hello", "world"]).at(1);                 // the bytes of "world"
 *  ```
 *
 *  @packageDocumentation
 */

import addon from "./native-addon.cjs";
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
    engineFamilies,
} from "./engines.js";
import {
    CapabilityName,
    DeviceKind,
    FindResult,
    MissingKernelError,
    SizeArray as AnySizeArray,
    StringsTape,
    TapeOffsets,
    ThreadsStream,
    Utf8NormalFormValue,
    requireBytes,
    requireTape,
    writeTape,
} from "./types.js";

export { Utf8NormalForm } from "./types.js";
export type {
    CapabilityName,
    DeviceKind,
    FindResult,
    MissingKernelError,
    TapeOffsets,
    Utf8NormalFormValue,
};
export type {
    Bm25Options,
    CallOptions,
    CaseSensitivity,
    DistancesOptions,
    Groups,
    LevenshteinSettings,
    Matches,
    OverlapsOptions,
    RegexSettings,
    Rewritten,
    SubdocumentsSettings,
    SubstringsSettings,
} from "./engines.js";

/** Lowercase capability names, like `haswell`, `neon` or `cuda`, mapped to their `BigInt` bits, and
 *  the `cpus`, `gpus` and `any` groups to theirs. */
export const Capability: Readonly<Record<CapabilityName, bigint>> =
    Object.freeze(addon.Capability);

/** The device kinds, in the order the addon numbers them. */
const deviceKinds: readonly DeviceKind[] = ["cpu", "cuda", "rocm", "metal"];

/** The addon's number for `kind`, throwing for an unknown one. */
function deviceKindIndex(kind: DeviceKind): number {
    const index = deviceKinds.indexOf(kind);
    if (index < 0) throw new TypeError(`Unknown device kind: ${kind}`);
    return index;
}

/** One device StringZilla knows: the host CPU, or a GPU by its runtime's own ordinal, the one
 *  `cudaSetDevice` or `hipSetDevice` takes, or the position in Metal's device list.
 *
 *  Every call of this binding runs on the CPU and dispatches over its
 *  {@link Device.capabilitiesEnabled}, so a GPU device only reports its masks here. */
export class Device {
    /**
     *  @param kind - The runtime the device belongs to
     *  @param ordinal - The runtime's own index of the device, below {@link Device.count}
     *  @throws Without a device of `kind`, or past the last one
     */
    constructor(
        readonly kind: DeviceKind,
        readonly ordinal: number = 0,
    ) {
        if (
            !Number.isInteger(ordinal) ||
            ordinal < 0 ||
            ordinal >= Device.count(kind)
        )
            throw new RangeError(`No ${kind} device at ordinal ${ordinal}`);
    }

    /** The host CPU, which every build has. */
    static get cpu(): Device {
        return new Device("cpu", 0);
    }

    /** How many devices of `kind` the process sees: one CPU, or the GPUs its runtime counts, zero
     *  without one. */
    static count(kind: DeviceKind): number {
        return addon.deviceCount(deviceKindIndex(kind));
    }

    /** The capabilities this device runs, compiled in or not, as a bitmask. */
    get capabilitiesDetected(): bigint {
        return addon.capabilitiesDetected(
            deviceKindIndex(this.kind),
            this.ordinal,
        );
    }

    /** The capabilities compiled into this build that this device runs, as a bitmask. */
    get capabilitiesCompiled(): bigint {
        return addon.capabilitiesCompiled(
            deviceKindIndex(this.kind),
            this.ordinal,
        );
    }

    /** The capabilities this device's calls run: detected and compiled at once, as a bitmask. On
     *  the CPU it always includes `Capability.serial`. */
    get capabilitiesEnabled(): bigint {
        return addon.capabilitiesEnabled(
            deviceKindIndex(this.kind),
            this.ordinal,
        );
    }
}

/** An ordered collection of strings as one tape, which calls read without a copy. */
export class Strings extends StringsTape {
    /**
     *  Adopts a tape without a copy, like the `values` and `valueOffsets` of an Apache Arrow
     *  column.
     *
     *  @param bytes - The bytes of every string, back to back
     *  @param offsets - Offsets into `bytes`, one per string and one past the end of the last
     */
    constructor(
        readonly bytes: Uint8Array,
        readonly offsets: TapeOffsets,
    ) {
        super();
        requireTape(bytes, offsets);
    }

    /**
     *  Copies every text once, encoding strings straight into the tape.
     *
     *  @param texts - JavaScript strings, or the bytes of ones already encoded
     *  @returns A tape of 32-bit offsets, or of 64-bit ones past 4 GB
     */
    static from(texts: Iterable<string | Uint8Array>): Strings {
        const sources = Array.from(texts, (text) =>
            typeof text === "string" ? text : requireBytes(text),
        );
        const length = sources.reduce(
            (sum, text) => sum + Buffer.byteLength(text),
            0,
        );
        const OffsetsArray = length > 0xffffffff ? BigUint64Array : Uint32Array;
        const bytes = new Uint8Array(length);
        const offsets = new OffsetsArray(sources.length + 1);
        writeTape(sources, bytes, offsets);
        return new Strings(bytes, offsets);
    }
}

/**
 *  Searches for a short text in a long one.
 *
 *  @param haystack - Bytes to search in
 *  @param needle - Bytes to search for
 *  @returns Index of the first match, or -1 if not found
 */
export const find: (haystack: Uint8Array, needle: Uint8Array) => number =
    addon.find;

/**
 *  Searches for the last occurrence of a short text in a long one.
 *
 *  @param haystack - Bytes to search in
 *  @param needle - Bytes to search for
 *  @returns Index of the last match, or -1 if not found
 */
export const findLast: (haystack: Uint8Array, needle: Uint8Array) => number =
    addon.findLast;

/**
 *  Finds the first occurrence of a byte value.
 *
 *  @param haystack - Bytes to search in
 *  @param byte - Byte value to search for, from 0 to 255
 *  @returns Index of the first match, or -1 if not found
 */
export const findByte: (haystack: Uint8Array, byte: number) => number =
    addon.findByte;

/**
 *  Finds the last occurrence of a byte value.
 *
 *  @param haystack - Bytes to search in
 *  @param byte - Byte value to search for, from 0 to 255
 *  @returns Index of the last match, or -1 if not found
 */
export const findLastByte: (haystack: Uint8Array, byte: number) => number =
    addon.findLastByte;

/**
 *  Finds the first occurrence of any byte of a set.
 *
 *  @param haystack - Bytes to search in
 *  @param charset - The allowed byte values
 *  @returns Index of the first match, or -1 if not found
 */
export const findByteFrom: (
    haystack: Uint8Array,
    charset: Uint8Array,
) => number = addon.findByteFrom;

/**
 *  Finds the last occurrence of any byte of a set.
 *
 *  @param haystack - Bytes to search in
 *  @param charset - The allowed byte values
 *  @returns Index of the last match, or -1 if not found
 */
export const findLastByteFrom: (
    haystack: Uint8Array,
    charset: Uint8Array,
) => number = addon.findLastByteFrom;

/**
 *  Counts occurrences of a short text in a long one.
 *
 *  @param haystack - Bytes to search in
 *  @param needle - Bytes to search for
 *  @param overlap - Whether to count overlapping matches
 *  @returns Number of matches; an empty needle matches `haystack.length + 1` times
 */
export const count: (
    haystack: Uint8Array,
    needle: Uint8Array,
    overlap?: boolean,
) => number = addon.count;

/**
 *  Compares two texts for equality.
 *
 *  @param first - First bytes to compare
 *  @param second - Second bytes to compare
 *  @returns Whether both hold the same bytes
 */
export const equal: (first: Uint8Array, second: Uint8Array) => boolean =
    addon.equal;

/**
 *  Compares two texts lexicographically.
 *
 *  @param first - First bytes to compare
 *  @param second - Second bytes to compare
 *  @returns -1 if `first` goes before `second`, 0 if they are equal, 1 if it goes after
 */
export const compare: (first: Uint8Array, second: Uint8Array) => number =
    addon.compare;

/**
 *  Sums all byte values.
 *
 *  @param bytes - Bytes to sum
 *  @returns Sum of all byte values
 */
export const byteSum: (bytes: Uint8Array) => number = addon.byteSum;

/**
 *  Computes StringZilla's fast hash.
 *
 *  @param bytes - Bytes to hash
 *  @param seed - Optional seed, defaulting to 0
 *  @returns 64-bit hash value
 */
export const hash: (bytes: Uint8Array, seed?: number | bigint) => bigint =
    addon.hash;

/** Stateful hasher for data that arrives in chunks. */
export interface Hasher {
    /**
     *  Hashes one more chunk.
     *
     *  @param bytes - Chunk to hash
     *  @returns This hasher, for chaining
     */
    update(bytes: Uint8Array): this;

    /** The 64-bit hash of every chunk so far. */
    digest(): bigint;

    /** Starts over with the seed the hasher was constructed with, returning this hasher. */
    reset(): this;
}

/** Constructs a {@link Hasher} from an optional seed, a non-negative integer that fits in 64 bits,
 *  defaulting to 0. */
export const Hasher: new (seed?: number | bigint) => Hasher = addon.Hasher;

/**
 *  Computes the SHA-256 digest.
 *
 *  @param bytes - Bytes to hash
 *  @returns 32-byte SHA-256 digest
 */
export const sha256: (bytes: Uint8Array) => Buffer = addon.sha256;

/** Stateful SHA-256 hasher for data that arrives in chunks. */
export interface Sha256 {
    /**
     *  Hashes one more chunk.
     *
     *  @param bytes - Chunk to hash
     *  @returns This hasher, for chaining
     */
    update(bytes: Uint8Array): this;

    /** The 32-byte SHA-256 digest of every chunk so far. */
    digest(): Buffer;

    /** The SHA-256 digest of every chunk so far, as 64 lowercase hexadecimal digits. */
    hexdigest(): string;

    /** Starts over with no chunks hashed, returning this hasher. */
    reset(): this;
}

/** Constructs a {@link Sha256}. */
export const Sha256: new () => Sha256 = addon.Sha256;

/**
 *  Applies full Unicode case folding to UTF-8.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param validate - If true, validates UTF-8 and throws on invalid input
 *  @returns Case-folded UTF-8, possibly longer than the input due to expansions
 */
export const utf8UncasedFold: (
    bytes: Uint8Array,
    validate?: boolean,
) => Buffer = addon.utf8UncasedFold;

/**
 *  Finds the first occurrence of `needle` in `haystack` under full Unicode case folding.
 *
 *  @param haystack - UTF-8 encoded haystack
 *  @param needle - UTF-8 encoded needle
 *  @param validate - If true, validates UTF-8 and throws on invalid input
 *  @returns The byte `index` and the matched byte `length`; `index` is -1 if not found
 */
export const utf8UncasedSearch: (
    haystack: Uint8Array,
    needle: Uint8Array,
    validate?: boolean,
) => FindResult = addon.utf8UncasedSearch;

/** Uncased UTF-8 needle prepared once, over its own copy of the bytes, for repeated searches. */
export interface Utf8UncasedNeedle {
    /**
     *  Finds the first occurrence of the needle in `haystack` under full Unicode case folding.
     *
     *  @param haystack - UTF-8 encoded haystack
     *  @param validate - If true, validates UTF-8 and throws on invalid input
     *  @returns The byte `index` and the matched byte `length`; `index` is -1 if not found
     */
    findIn(haystack: Uint8Array, validate?: boolean): FindResult;
}

/** Constructs a {@link Utf8UncasedNeedle} from a UTF-8 encoded needle, validated on request. */
export const Utf8UncasedNeedle: new (
    needle: Uint8Array,
    validate?: boolean,
) => Utf8UncasedNeedle = addon.Utf8UncasedNeedle;

/**
 *  Counts the Unicode codepoints in UTF-8.
 *
 *  JavaScript strings are UTF-16, so `String.prototype.length` counts code units and disagrees with
 *  this for anything outside the Basic Multilingual Plane.
 *
 *  @param bytes - UTF-8 encoded input
 *  @returns Number of codepoints
 */
export const utf8Count: (bytes: Uint8Array) => number = addon.utf8Count;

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
export const utf8Seek: (bytes: Uint8Array, index: number) => number =
    addon.utf8Seek;

/**
 *  Normalizes UTF-8 into a Unicode normal form.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param form - One of the `Utf8NormalForm` constants
 *  @param validate - If true, validates UTF-8 and throws on invalid input
 *  @returns Normalized UTF-8
 */
export const utf8Normalize: (
    bytes: Uint8Array,
    form: Utf8NormalFormValue,
    validate?: boolean,
) => Buffer = addon.utf8Normalize;

/**
 *  Finds the first byte violating a Unicode normal form.
 *
 *  @param bytes - UTF-8 encoded input
 *  @param form - One of the `Utf8NormalForm` constants
 *  @returns Byte index of the first violation, or -1 if already normalized
 */
export const utf8FindDenormalized: (
    bytes: Uint8Array,
    form: Utf8NormalFormValue,
) => number = addon.utf8FindDenormalized;

/** Iterator over segments of UTF-8, as `subarray` views of the text it keeps alive. */
export interface Utf8Segments<
    Text extends Uint8Array = Uint8Array,
> extends IterableIterator<Text> {
    /** The next segment, or `done` once the text is exhausted. */
    next(): IteratorResult<Text, undefined>;

    /** This iterator, so it can be spread or used in `for...of` directly. */
    [Symbol.iterator](): this;
}

/** Constructs a segment iterator over UTF-8, validated on request. */
export type Utf8SegmentsConstructor = new <Text extends Uint8Array>(
    text: Text,
    validate?: boolean,
) => Utf8Segments<Text>;

/** Iterator over TR29 word segments: `for (const word of new Utf8Wordbreaks(text)) ...` */
export const Utf8Wordbreaks: Utf8SegmentsConstructor = addon.Utf8Wordbreaks;

/** Iterator over TR29 grapheme clusters, including multi-codepoint ZWJ emoji. */
export const Utf8Graphemes: Utf8SegmentsConstructor = addon.Utf8Graphemes;

/** Iterator over TR29 sentence segments. */
export const Utf8Sentences: Utf8SegmentsConstructor = addon.Utf8Sentences;

/** Iterator over UAX14 line-break opportunities. */
export const Utf8Linebreaks: Utf8SegmentsConstructor = addon.Utf8Linebreaks;

/** Where the engines run: `Stream.cpu(8)` splits the texts of a call over 8 threads. */
export class Stream extends ThreadsStream {
    /** A stream over the most threads a call may use, 0 standing for every processor this process
     *  may run on when the stream is made. */
    static cpu(threads: number = 0): Stream {
        return new Stream(threads === 0 ? addon.concurrency() : threads);
    }
}

/** The integers of the engines' outputs, `BigUint64Array`. */
export const SizeArray = BigUint64Array;
export type SizeArray = AnySizeArray;

const engineRuntime: EngineRuntime = {
    SizeArray,
    prepare: (family, { bytes, offsets }, settings) =>
        addon.prepareEngine(
            engineFamilies.indexOf(family),
            bytes,
            offsets,
            ...settings,
        ),
    run: ({ handle }, verb, threads, { bytes, offsets }, parameters) => {
        const flat = parameters.flatMap((parameter): unknown[] =>
            parameter instanceof StringsTape
                ? [parameter.bytes, parameter.offsets]
                : [parameter],
        );
        return addon[verb](handle, BigInt(threads), bytes, offsets, ...flat);
    },
    checkStatus: addon.checkStatus,
};

/** Edit distances from a batch of queries, prepared once, to any number of candidates. */
export class LevenshteinEngine extends LevenshteinVerbs {
    /**
     *  @param queries - Patterns every candidate is scored against
     */
    constructor(queries: Strings, settings: LevenshteinSettings = {}) {
        super(engineRuntime, queries, settings);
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
}

/** A vocabulary of needles found in one pass over each haystack. */
export class SubstringsEngine extends SubstringsVerbs {
    /**
     *  @param needles - The vocabulary, with no empty needle
     */
    constructor(needles: Strings, settings: SubstringsSettings = {}) {
        super(engineRuntime, needles, settings);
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
}
