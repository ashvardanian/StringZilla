/**
 *  @file javascript/stringzilla-browser-extended.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief The `stringzilla/wasm-extended` entry, which loads the 64-bit module on import.
 *
 *  An opt-in twin of `stringzilla/wasm`, with Memory64, shared memory and Relaxed SIMD. It throws
 *  where the engine or the page lacks one of them, so a caller can fall back to `stringzilla/wasm`.
 *
 *  @example
 *  ```js
 *  const { find } = await import("stringzilla/wasm-extended").catch(() =>
 *  import("stringzilla/wasm")); ```
 *
 *  @packageDocumentation
 */

export { Utf8NormalForm } from "./types.js";
export type {
    CapabilityName,
    DeviceKind,
    FindResult,
    MissingKernelError,
    TapeOffsets,
    Utf8NormalFormValue,
} from "./types.js";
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
export {
    Capability,
    Device,
    Hasher,
    LevenshteinEngine,
    NgramsEngine,
    RegexEngine,
    Sha256,
    SizeArray,
    Stream,
    Strings,
    SubdocumentsEngine,
    SubstringsEngine,
    Utf8Graphemes,
    Utf8Linebreaks,
    Utf8Sentences,
    Utf8UncasedNeedle,
    Utf8Wordbreaks,
    byteSum,
    compare,
    count,
    equal,
    find,
    findByte,
    findByteFrom,
    findLast,
    findLastByte,
    findLastByteFrom,
    hash,
    sha256,
    utf8Count,
    utf8FindDenormalized,
    utf8Normalize,
    utf8Seek,
    utf8UncasedSearch,
    utf8UncasedFold,
} from "./stringzilla-wasm.js";
import { initWasm } from "./stringzilla-wasm.js";
import { detectWasmExtended } from "./wasm-probes.js";

if (!detectWasmExtended())
    throw new Error(
        "The extended StringZilla module needs Memory64, Relaxed SIMD and a cross-origin isolated page",
    );

const { default: StringZillaModule } =
    await import("stringzilla/wasm64-v128relaxed");
initWasm(await StringZillaModule());
