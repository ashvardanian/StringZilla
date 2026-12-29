# StringZilla for JavaScript

StringZilla brings SIMD-accelerated string kernels to JavaScript, as a native __Node-API__ addon for servers and as __WebAssembly__ modules for browsers, with one API over both.
Every function takes bytes, any `Uint8Array` or Node `Buffer`, and none takes a JavaScript string, which holds UTF-16.
Byte offsets, lengths, counts and sums are plain numbers, with `-1` for not found, while 64-bit hashes and capability masks are `BigInt` values, suffixed with `n`.

## Installation

Install the package from npm:

```sh
npm install stringzilla
```

Then import what you need by name, or everything under one:

```js
import { find, Strings } from "stringzilla";
import * as sz from "stringzilla";
```

CommonJS works as well, with `const sz = require("stringzilla")`, and TypeScript declarations come with the package.

The addon requires Node.js 22 or newer.
Supported platforms get a prebuilt one from their `@stringzilla/<platform>-<arch>` package, and elsewhere the install compiles it through `cmake-js`, which needs CMake and a C compiler.
A checkout builds it with `npm run prebuild`, which stages the addon under `prebuilds/` where the loader finds it first, and compiles the TypeScript with `npm run build-js`.

## Runtime Dispatch

Every call runs on the CPU and dispatches to the best kernel of its enabled capabilities, a `BigInt` bitmask a `Device` reports:

```js
const cpu = sz.Device.cpu;
console.log(cpu.capabilitiesEnabled); // what dispatch uses
console.log((cpu.capabilitiesEnabled & sz.Capability.haswell) !== 0n);
```

`capabilitiesEnabled` is the one you usually want, and derives from two independent axes:

- `capabilitiesDetected`: what this device can execute.
- `capabilitiesCompiled`: what this build contains for the device, from the ISA probes at build time and, on a GPU, the codes each unit carries.
- `capabilitiesEnabled`: what dispatch uses, both axes at once.

`capabilitiesDetected` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.
The enabled set always keeps the `serial` fallback.

A `Device` is the host CPU or one GPU of a runtime, named by that runtime's own ordinal:

```js
sz.Device.count("cpu");            // 1
const gpu = new sz.Device("cuda"); // throws without a CUDA device, or past the last one
gpu.capabilitiesEnabled;         // what that GPU runs, like `Capability.cuda`
```

- `Device.cpu` is the host CPU, which every build has.
- `Device.count(kind)` counts the devices of `"cpu"`, `"cuda"`, `"rocm"` or `"metal"`, zero without a GPU of that kind.
- `new Device(kind, ordinal)` throws a `RangeError` past the last device.

`Capability` maps each lowercase capability name, like `haswell`, `neon` or `cuda`, to its bit, and the `cpus`, `gpus` and `any` groups to theirs.
It is built at load from the C library's own names.

Threads are asked for by the call: a [batch engine](#batch-engines) takes a `Stream`, and everything else runs on the calling thread.

## Runtimes

The binding is a native __Node-API__ addon, compiled from C against `node_api.h`.
Node-API is a stable, runtime-agnostic ABI, so the same compiled `.node` addon runs beyond Node.js.
It also loads on __Bun__ and __Deno__ through their Node-API compatibility layers, which implement the `napi_*` interface that this addon links against.
No Bun- or Deno-specific build is required; the addon and its `node-gyp-build`-based loader are shared across all three runtimes.

## WebAssembly

The package also holds WebAssembly modules, with every function and class of the native addon.
They return a plain `Uint8Array` where the addon returns a `Buffer`, so decode it with `TextDecoder`.
On import, `stringzilla/wasm` probes the engine and loads the best of three 32-bit modules, `serial`, `v128` or `v128relaxed`:

```js
import { find } from "stringzilla/wasm";

const encoder = new TextEncoder();
find(encoder.encode("hello world"), encoder.encode("world")); // 6
```

Each module is its own package subpath, like `stringzilla/wasm32-v128`, so a bundler splits them and a page fetches only the one it runs.
A page without a bundler maps those subpaths itself:

```html
<script type="importmap">
    {
        "imports": {
            "stringzilla/wasm": "https://cdn.jsdelivr.net/npm/stringzilla@6/wasm/stringzilla.js",
            "stringzilla/wasm32-serial": "https://cdn.jsdelivr.net/npm/stringzilla@6/wasm/stringzilla-wasm32-serial.js",
            "stringzilla/wasm32-v128": "https://cdn.jsdelivr.net/npm/stringzilla@6/wasm/stringzilla-wasm32-v128.js",
            "stringzilla/wasm32-v128relaxed": "https://cdn.jsdelivr.net/npm/stringzilla@6/wasm/stringzilla-wasm32-v128relaxed.js"
        }
    }
</script>
```

The opt-in `stringzilla/wasm-extended` loads a 64-bit module, whose memory grows past 2 GB, in Node.js 24 or a cross-origin isolated page, and throws elsewhere:

```js
const sz = await import("stringzilla/wasm-extended").catch(() => import("stringzilla/wasm"));
```

A module reads only its own memory, so bytes from outside are copied there on every call.
Keep what you search repeatedly in [`Strings`](#collections-of-strings), which live inside that memory and are read in place.
Three differences follow:

- When the memory grows, views taken before throw a `TypeError`, so take them again with `at` rather than keeping them.
- Collections, prepared needles, segment iterators and engines free their memory when collected, or at once with `dispose()`, which the native addon does not need.
- In `stringzilla/wasm-extended` that memory is shared, and browsers decode only a copy of it: `new TextDecoder().decode(bytes.slice())`.

## Collections of Strings

`Strings` holds many strings as one tape, their `bytes` back to back and the `offsets` between them, the layout of Apache Arrow.
`Strings.from` encodes JavaScript strings straight into it, or copies bytes already encoded.

```js
const names = sz.Strings.from(["banana", "apple", "cherry"]);
assert.strictEqual(names.count, 3);
assert.strictEqual(sz.find(names.at(1), Buffer.from("pl")), 2);
assert.strictEqual(new TextDecoder().decode(names.at(-1)), "cherry");
```

The constructor adopts an existing tape with 32-bit or 64-bit offsets, without a copy in Node.js, so an Arrow column goes in as it is:

```js
const column = new sz.Strings(Buffer.from("helloworld"), Int32Array.of(0, 5, 10));
for (const text of column) text; // views of "hello" and "world"
```

## Searching and Counting

`find` and `findLast` locate a needle inside a haystack, returning the byte offset, or `-1` when absent.
An empty needle matches at `0` for `find` and at the haystack length for `findLast`.

```js
import assert from "node:assert";

const haystack = Buffer.from("hello world, hello node");
const needle = Buffer.from("hello");

assert.strictEqual(sz.find(haystack, needle), 0);
assert.strictEqual(sz.findLast(haystack, needle), 13);
```

`findByte` and `findLastByte` search for a single byte value, a number in `0`–`255`, returning the first or last offset, or `-1`.

```js
assert.strictEqual(sz.findByte(haystack, 0x6f), 4);      // first 'o'
assert.strictEqual(sz.findLastByte(haystack, 0x6f), 20); // last 'o'
```

`findByteFrom` and `findLastByteFrom` search for the first or last byte that belongs to a set.
The set is passed as the allowed byte values, one after another.

```js
const vowels = Buffer.from("aeiou");
assert.strictEqual(sz.findByteFrom(haystack, vowels), 1);      // first 'e'
assert.strictEqual(sz.findLastByteFrom(haystack, vowels), 22); // last 'e' in "node"
```

`count` returns how many times a needle occurs in a haystack.
Pass `true` as the third argument to count overlapping matches; the default is non-overlapping.
An empty needle matches at every offset, the end included, so it counts `haystack.length + 1` times.

```js
assert.strictEqual(sz.count(Buffer.from("aaaa"), Buffer.from("aa")), 2);       // non-overlapping
assert.strictEqual(sz.count(Buffer.from("aaaa"), Buffer.from("aa"), true), 3); // overlapping
```

## Comparison and Equality

`equal` reports whether two buffers hold identical bytes, returning a JavaScript boolean.
`compare` orders two buffers lexicographically, returning `-1`, `0`, or `1` as a plain number.

```js
assert.strictEqual(sz.equal(Buffer.from("abc"), Buffer.from("abc")), true);
assert.strictEqual(sz.compare(Buffer.from("abc"), Buffer.from("abd")), -1);
```

## Hashing and Checksums

`hash` computes StringZilla's fast 64-bit hash of a buffer, returned as a `BigInt`.
An optional second argument seeds the hash and accepts a `BigInt` or a number, defaulting to `0`.
A seed that is not a non-negative integer within 64 bits throws a `RangeError`, here and in the `Hasher` constructor.

```js
sz.hash(Buffer.from("hello"));        // => 64-bit BigInt
sz.hash(Buffer.from("hello"), 42n);   // seeded
```

`byteSum` returns the arithmetic sum of all byte values in a buffer, a cheap checksum.

```js
assert.strictEqual(sz.byteSum(Buffer.from([1, 2, 3])), 6);
```

The `Hasher` class computes the same fast hash incrementally over chunks.
Construct it with an optional seed, feed data with `update`, read the running result with `digest`, and rewind to the initial seed with `reset`.
Both `update` and `reset` return the hasher, so calls can be chained.

```js
const h = new sz.Hasher(42n);
h.update(Buffer.from("hel")).update(Buffer.from("lo"));
assert.strictEqual(h.digest(), sz.hash(Buffer.from("hello"), 42n)); // 64-bit BigInt
h.reset();                                                          // back to the seed state
```

`sha256` computes the SHA-256 digest of a buffer in one call, returning a 32-byte `Buffer`, or a `Uint8Array` from WebAssembly.

```js
sz.sha256(Buffer.from("hello")).toString("hex");
```

The `Sha256` class streams the same digest over chunks.
Use `update` to add data, then `digest` for a 32-byte `Buffer`, `hexdigest` for the 64-character lowercase hex string, or `reset` to start over.

```js
const s = new sz.Sha256();
s.update(Buffer.from("hel")).update(Buffer.from("lo"));
assert.strictEqual(s.hexdigest(), "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");
```

## Case Folding and Normalization

These functions operate on UTF-8 encoded buffers and apply full Unicode case folding.
Each accepts an optional trailing `validate` boolean; when `true`, the input is checked for valid UTF-8 and an error is thrown otherwise.

`utf8UncasedFold` returns a new `Buffer` with the input case-folded.
The result may be longer than the input because some code points expand when folded.

```js
assert.strictEqual(sz.utf8UncasedFold(Buffer.from("Straße")).toString(), "strasse");
```

`utf8UncasedSearch` performs a case-insensitive substring search.
It returns an object `{ index, length }`, where `index` is the matched byte offset, or `-1` if not found, and `length` is the matched byte length, which can differ from the needle's length under folding.

```js
const { index, length } = sz.utf8UncasedSearch(Buffer.from("Hello WÖRLD"), Buffer.from("wörld"));
```

The `Utf8UncasedNeedle` class prepares a needle once for repeated searches, amortizing the folding setup.
It keeps its own copy of the needle bytes, so later writes to the source buffer do not affect it.
An empty needle matches at index `0` with length `0`, in both forms.
Construct it with the needle buffer and an optional `validate` flag, then call `findIn(haystack, validate?)`, which returns the same `{ index, length }` object.

```js
const needle = new sz.Utf8UncasedNeedle(Buffer.from("wörld"));
needle.findIn(Buffer.from("Hello WÖRLD")); // => { index, length }
```

## Unicode Normalization

`utf8Normalize` converts a UTF-8 buffer into one of the four Unicode normal forms, passed as a `Utf8NormalForm` constant: `NFD`, `NFC`, `NFKD`, or `NFKC`.
It returns a new `Buffer` and accepts the same optional trailing `validate` boolean as the case-folding functions.

```js
const decomposed = Buffer.from("café"); // "e" followed by a combining acute
assert.strictEqual(sz.utf8Normalize(decomposed, sz.Utf8NormalForm.NFC).toString(), "café");
```

`utf8FindDenormalized` checks a buffer against a normal form without rewriting it.
It returns the byte offset of the first violation, or `-1` when the input is already normalized.

```js
assert.strictEqual(sz.utf8FindDenormalized(Buffer.from("café"), sz.Utf8NormalForm.NFC), -1);
assert.strictEqual(sz.utf8FindDenormalized(decomposed, sz.Utf8NormalForm.NFC), 4);
```

## Unicode Segmentation

Four iterable classes lazily split a UTF-8 buffer into TR29 and UAX14 segments: `Utf8Wordbreaks` for words, `Utf8Graphemes` for grapheme clusters, `Utf8Sentences` for sentences, and `Utf8Linebreaks` for line-break opportunities.
Each is constructed with the source buffer and an optional `validate` flag, and is its own iterator, yielding zero-copy `subarray` views into the buffer it keeps alive.

```js
const words = [...new sz.Utf8Wordbreaks(Buffer.from("Hello world!"))].map((b) => b.toString());
assert.deepStrictEqual(words, ["Hello", " ", "world", "!"]);

const graphemes = [...new sz.Utf8Graphemes(Buffer.from("a👩‍👩‍👧‍👦b"))].map((b) => b.toString());
assert.deepStrictEqual(graphemes, ["a", "👩‍👩‍👧‍👦", "b"]); // the ZWJ family is one cluster
```

`utf8Count` returns the number of codepoints in a UTF-8 buffer, and `utf8Seek` the byte offset of the one at a given index, or `-1` past the end.

```js
assert.strictEqual(sz.utf8Count(Buffer.from("héllo")), 5);
assert.strictEqual(sz.utf8Seek(Buffer.from("héllo"), 2), 3);
```

## Batch Engines

Five engines prepare a batch of queries or a vocabulary once, and then run over whole `Strings` in one call.
Outputs with one integer per item are a `SizeArray`, which is a `BigUint64Array`, except in the 32-bit WebAssembly modules, where it is a `Uint32Array`.

| Engine               | Prepares                      | Verbs                                                 |
| :------------------- | :---------------------------- | :---------------------------------------------------- |
| `LevenshteinEngine`  | queries                       | `distances`                                           |
| `NgramsEngine`       | queries and N-gram widths     | `overlaps`, `sketches`                                |
| `SubstringsEngine`   | needles                       | `contains`, `counts`, `find`, `replace`, `bm25Scores` |
| `RegexEngine`        | RE2 patterns                  | `contains`, `counts`, `find`, `replace`, `extract`    |
| `SubdocumentsEngine` | JSONPath or XPath expressions | `contains`, `counts`, `find`                          |

```js
const engine = new sz.LevenshteinEngine(sz.Strings.from(["kitten"]));
engine.distances(sz.Strings.from(["sitting", "mitten"])); // [3n, 1n]
```

Every match comes as a row of four integers in one flat array: the text, the needle, the byte offset and the byte length.
The rows of text `i` start at row `offsets[i]`:

```js
const digits = new sz.RegexEngine(sz.Strings.from(["[0-9]+"]));
const { matches, offsets } = digits.find(sz.Strings.from(["a 12 b 345", "none"]));
// matches: [0n, 0n, 2n, 2n, 0n, 0n, 7n, 3n], offsets: [0n, 2n, 2n]
```

`replace` returns the `bytes` and `offsets` of the rewritten texts, which make a `Strings` again:

```js
const { bytes, offsets: ends } = digits.replace(sz.Strings.from(["a 12"]), sz.Strings.from(["<$0>"]));
Buffer.from(new sz.Strings(bytes, ends).at(0)).toString(); // "a <12>"
```

Options go last, in one object.
`out` reuses memory instead of allocating, and `stream` splits the texts over threads of the native addon, where `Stream.cpu()` takes every processor the process may use:

```js
const stream = sz.Stream.cpu(8);
engine.distances(sz.Strings.from(["sitting", "mitten"]), { bound: 2, stream });
```

A call blocks until it is done on any count of threads, and a WebAssembly module runs on one, whatever the count.
A malformed pattern, path or document throws a `SyntaxError` that names its index.
