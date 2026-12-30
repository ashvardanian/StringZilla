/**
 *  @file javascript/stringzilla-browser.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief The `stringzilla/wasm` entry, which loads the best 32-bit module on import.
 *
 *  A top-level await probes the engine first. Each module, `serial`, `v128` or `v128relaxed`, is
 *  its own package subpath, so a bundler splits them and fetches only the one the engine validates.
 *
 *  @example
 *  ```js
 *  import { find } from "stringzilla/wasm";
 *  const encoder = new TextEncoder();
 *  console.log(find(encoder.encode("hello world"), encoder.encode("world"))); // 6
 *  ```
 *
 *  @packageDocumentation
 */

export { NormalForm } from "./types.js";
export type {
    CapabilityName,
    DeviceKind,
    UTF8UncasedMatch,
    MissingKernelError,
    TapeOffsets,
    NormalFormValue,
} from "./types.js";
export type {
    BM25Options,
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
    SHA256,
    SizeArray,
    Stream,
    Strings,
    SubdocumentsEngine,
    SubstringsEngine,
    UTF8Graphemes,
    UTF8Linebreaks,
    UTF8Sentences,
    UTF8UncasedNeedle,
    UTF8Wordbreaks,
    bytesum,
    order,
    count,
    equal,
    find,
    findByte,
    findByteset,
    rfind,
    rfindByte,
    rfindByteset,
    hash,
    sha256,
    utf8Count,
    utf8FindDenormalized,
    utf8Normalize,
    utf8Seek,
    utf8UncasedSearch,
    utf8UncasedFold,
} from "./stringzilla-wasm.js";
import { initWASM } from "./stringzilla-wasm.js";
import { detectWASMCapability, type WASMCapability } from "./wasm-probes.js";

/** Literal subpaths, which bundlers and Node resolve through the package `exports`. */
const modules: Record<
    WASMCapability,
    () => Promise<{ default: () => Promise<any> }>
> = {
    v128relaxed: () => import("stringzilla/wasm32-v128relaxed"),
    v128: () => import("stringzilla/wasm32-v128"),
    serial: () => import("stringzilla/wasm32-serial"),
};

const { default: StringZillaModule } = await modules[detectWASMCapability()]();
initWASM(await StringZillaModule());
