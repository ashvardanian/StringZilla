/**
 *  @file javascript/types.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief What the native and the WebAssembly packages share: names, errors and the tape of
 *      strings.
 *
 *  @packageDocumentation
 */

/** A capability name, as `Capability` keys it: one capability, or the `cpus`, `gpus` and `any`
 *  groups. */
export type CapabilityName =
    | "serial"
    | "westmere"
    | "goldmont"
    | "haswell"
    | "skylake"
    | "icelake"
    | "neon"
    | "neonaes"
    | "neonsha"
    | "sve"
    | "sve2"
    | "sve2aes"
    | "rvv"
    | "rvvcrypto"
    | "v128"
    | "v128relaxed"
    | "loongsonasx"
    | "powervsx"
    | "cuda"
    | "ampere"
    | "hopper"
    | "blackwell"
    | "rocm"
    | "cdna3"
    | "cdna4"
    | "cdna5"
    | "metal"
    | "cpus"
    | "gpus"
    | "any";

/** The runtime a device belongs to. */
export type DeviceKind = "cpu" | "cuda" | "rocm" | "metal";

/** The error a call throws when no kernel serves it under the capabilities it may use, told apart
 *  by its `code` in Node's own convention. */
export interface MissingKernelError extends Error {
    code: "ERR_MISSING_KERNEL";
}

/** Where an uncased search matched: the byte `index`, -1 if not found, and the matched byte
 *  `length`. */
export interface FindResult {
    index: number;
    length: number;
}

/** Unicode normalization forms for `utf8Normalize` and `utf8FindDenormalized`. */
export const Utf8NormalForm = Object.freeze({
    NFD: 0,
    NFC: 1,
    NFKD: 2,
    NFKC: 3,
} as const);

/** One of the {@link Utf8NormalForm} constants. */
export type Utf8NormalFormValue =
    (typeof Utf8NormalForm)[keyof typeof Utf8NormalForm];

/** Returns `bytes`, or throws for anything but a `Uint8Array`, a `Buffer` included. */
export function requireBytes(bytes: Uint8Array): Uint8Array {
    // The tag, unlike `instanceof`, also names an array of another realm.
    if (bytes?.[Symbol.toStringTag] !== "Uint8Array")
        throw new TypeError("Expected a Uint8Array");
    return bytes;
}

/** The offsets of a tape. StringZilla makes unsigned ones, and Apache Arrow holds them signed. */
export type TapeOffsets =
    Uint32Array | Int32Array | BigUint64Array | BigInt64Array;

/** Throws unless `offsets` start and end within `bytes`, which takes no pass over them. */
export function requireTape(bytes: Uint8Array, offsets: TapeOffsets): void {
    requireBytes(bytes);
    if (
        !/^(Uint32|Int32|BigUint64|BigInt64)Array$/.test(
            offsets?.[Symbol.toStringTag],
        )
    )
        throw new TypeError("Expected offsets of 32-bit or 64-bit integers");
    if (!offsets.length)
        throw new RangeError("A tape of N strings needs N + 1 offsets");
    const first = Number(offsets[0]);
    const last = Number(offsets[offsets.length - 1]);
    if (first < 0 || last < first || last > bytes.length)
        throw new RangeError(
            `Offsets from ${first} to ${last} leave the ${bytes.length} bytes`,
        );
}

/** Copies every text to `bytes` back to back, and the end of each to `offsets` after a zero.
 *  Returns the bytes written. */
export function writeTape(
    texts: readonly (string | Uint8Array)[],
    bytes: Uint8Array,
    offsets: Uint32Array | BigUint64Array,
): number {
    const encoder = new TextEncoder();
    const isWide = offsets instanceof BigUint64Array;
    // Browsers refuse to encode into shared memory
    const isShared = !(bytes.buffer instanceof ArrayBuffer);
    let end = 0;
    for (let index = 0; index < texts.length; ++index) {
        const text = texts[index];
        if (typeof text === "string" && !isShared)
            end += encoder.encodeInto(text, bytes.subarray(end)).written;
        else {
            const encoded =
                typeof text === "string" ? encoder.encode(text) : text;
            bytes.set(encoded, end);
            end += encoded.length;
        }
        if (isWide) offsets[index + 1] = BigInt(end);
        else offsets[index + 1] = end;
    }
    return end;
}

/** An ordered collection of strings as one tape, the layout of Apache Arrow: string `i` spans
 *  `offsets[i]` to `offsets[i + 1]` of `bytes`. */
export abstract class StringsTape implements Iterable<Uint8Array> {
    /** The bytes of every string, back to back. */
    abstract get bytes(): Uint8Array;

    /** Offsets into `bytes`, one per string and one past the end of the last. */
    abstract get offsets(): TapeOffsets;

    /** Number of strings. */
    get count(): number {
        return this.offsets.length - 1;
    }

    /**
     *  Views one string, without a copy.
     *
     *  @param index - Position of the string, counted from the end when negative
     *  @returns A fresh view of its bytes
     *  @throws Past either end
     */
    at(index: number): Uint8Array {
        const { offsets } = this;
        const count = offsets.length - 1;
        const position = index < 0 ? index + count : index;
        if (!Number.isInteger(position) || position < 0 || position >= count)
            throw new RangeError(`No string at ${index} among ${count}`);
        return this.bytes.subarray(
            Number(offsets[position]),
            Number(offsets[position + 1]),
        );
    }

    /** Views every string in order. */
    *[Symbol.iterator](): IterableIterator<Uint8Array> {
        for (let index = 0; index < this.count; ++index) yield this.at(index);
    }
}

/** Where a batch verb of an engine runs. */
export abstract class ThreadsStream {
    /** @param threads - The most threads a call runs on, at least one */
    protected constructor(readonly threads: number) {
        if (!Number.isSafeInteger(threads) || threads < 0)
            throw new RangeError(
                `Expected a count of threads, or 0 for every processor, got ${threads}`,
            );
    }
}

/** Pointer-width unsigned integers, `BigUint64Array` everywhere but in a 32-bit WASM module. */
export type SizeArray = Uint32Array | BigUint64Array;
