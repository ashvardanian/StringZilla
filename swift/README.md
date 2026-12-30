# StringZilla for Swift

StringZilla is a __Foundation-free__ Swift package that runs everywhere a Swift toolchain does, __not just on Apple platforms__.
Its SIMD-accelerated string kernels are built directly on the C core, so the same search, comparison, hashing, and Unicode-aware methods work identically on __Linux servers and embedded targets__ as they do on macOS, iOS, tvOS, watchOS, and visionOS.
There is no dependency on Foundation, `Darwin`, or any Apple-only runtime, which keeps binaries small and portable.

The package adds these methods directly to `String`, `String.UTF8View`, and `Substring.UTF8View`, all operating on the underlying UTF-8 bytes without intermediate copies.
The one exception is a lazily bridged `NSString`, whose UTF-8 bytes are not contiguous, so each call copies them first.
All operations are exposed through the `Viewable` protocol, which every supported string type conforms to.
Search methods return native Swift `String.Index` values or a `Range<Index>`, so results splice cleanly back into your strings.
The package declares its own `Error` and `Hasher`, so a file that imports it writes `Swift.Error` and `Swift.Hasher` for the standard types.

## Installation

Add StringZilla as a Swift Package Manager dependency in your `Package.swift`.

```swift
let package = Package(
    name: "MyApp",
    dependencies: [
        .package(url: "https://github.com/ashvardanian/StringZilla.git", from: "6.0.0")
    ],
    targets: [
        .target(
            name: "MyApp",
            dependencies: [
                .product(name: "StringZilla", package: "StringZilla")
            ]
        )
    ]
)
```

SwiftPM downloads the C kernels prebuilt, as the release's `StringZillaC` artifact bundle for Apple platforms, Linux, Android, Windows and WebAssembly, so no C toolchain is needed.
A checkout builds its own with CMake and points `STRINGZILLA_SWIFT_ARTIFACT` at it, relative to the package root:

```sh
cmake --preset swift
cmake --build --preset swift
STRINGZILLA_SWIFT_ARTIFACT=build_swift/StringZillaC.artifactbundle swift test
```

Then import the module where you need it.

```swift
import StringZilla
```

The product name is `StringZilla`; importing it pulls in both the Swift extension and the underlying C kernels.

## Searching and Counting

Substring search returns the `Index?` of the first or last match, or `nil` when the needle is absent.

```swift
let haystack = "Hello, world! Hello, Swift!"
let first = haystack.find("Hello") // Index of position 0
let last = haystack.rfind("Hello") // Index of the second "Hello"
assert(first == haystack.startIndex)
assert(haystack.find("Rust") == nil)
```

Byte-set search locates the first or last byte that belongs to, or is excluded from, a set of characters.
The character set is itself any string-like value, treated as a bag of bytes.

```swift
let text = "  trim me  "
let firstNonSpace = text.findNotByteset(" ") // first non-blank byte
let lastNonSpace = text.rfindNotByteset(" ") // last non-blank byte
let firstVowel = text.findByteset("aeiou")   // first vowel
let lastVowel = text.rfindByteset("aeiou")   // last vowel
```

All six finders are generic over the needle type, so you can search a `String` for a `String.UTF8View` needle and vice versa.

## Comparison and Equality

Comparisons are SIMD-accelerated and return an `Ordering` of `.less`, `.equal`, or `.greater`, or a `Bool`.

```swift
assert("apple".order("banana") == .less)       // byte-order lexicographic
assert("abc".equal("abc"))                     // byte-level equality
```

`utf8UncasedOrder(_:)` performs the same ordering but with full Unicode case folding, so `"STRASSE"` and `"straße"` compare as equal.

```swift
assert("STRASSE".utf8UncasedOrder("straße") == .equal)
```

## Case Folding and Normalization

`utf8UncasedSearch(_:)` performs a case-insensitive search using full Unicode folding and returns a byte-accurate `Range<Index>?`.
The matched length can differ from the needle length, since folding can change byte counts.

```swift
if let range = "Grüße".utf8UncasedSearch("GRÜSSE") {
    print("matched", "Grüße"[range])
}
```

For repeated case-insensitive searches with the same needle, build a `UTF8UncasedNeedle` once and reuse it.
The needle is prepared once and never changes, so one needle can search from many threads at once.
An empty needle matches at the start of any haystack with an empty range.

```swift
let needle = try UTF8UncasedNeedle("hello")
let r = needle.searchIn("Say HELLO to the world")
assert(r != nil)
```

`utf8UncasedFold()` returns the fully case-folded UTF-8 bytes, which may be longer than the input since `"ß"` folds to `"ss"`.

```swift
let folded = try "Straße".utf8UncasedFold() // [UInt8] of "strasse"
assert(folded == Array("strasse".utf8))
```

Normalization is driven by `NormalForm`, one of `.nfc`, `.nfd`, `.nfkc`, or `.nfkd`.
`utf8Normalize(_:)` returns the normalized UTF-8 bytes and defaults to `.nfc`, and `utf8FindDenormalized(_:)` returns the `Index?` of the first non-conforming byte.

```swift
let nfc = try "e\u{0301}".utf8Normalize(.nfc)    // composed "é" bytes
assert("café".utf8FindDenormalized(.nfc) == nil) // already composed
let fi = try "\u{FB01}".utf8Normalize(.nfkc)     // ligature "ﬁ" → "fi" bytes
assert(fi == Array("fi".utf8))
let bad = "e\u{0301}".utf8FindDenormalized(.nfc) // Index of the violation
assert(bad != nil)
```

## Unicode Segmentation

These methods return byte-accurate `[Range<Index>]` arrays you can subscript back into the source string.

`utf8Wordbreaks()` splits into UAX-29 words that tile the input, so every byte belongs to exactly one word.

```swift
for range in "Hello, 世界!".utf8Wordbreaks() { // tiles the Latin run and the CJK run
    print("Hello, 世界!"[range])
}
```

`utf8SplitNewlines(skipEmpty:)` splits on the Unicode line-break characters and CRLF, and `utf8SplitWhitespaces(skipEmpty:)` splits on the 25 Unicode `White_Space` characters.
Both keep empty segments by default under the cross-language KEEP policy; pass `skipEmpty: true` to drop them.
With N delimiters you get N+1 segments, so `"a\n\nb\n".utf8SplitNewlines()` yields four ranges: `"a"`, `""`, `"b"`, and `""`.

```swift
let lines = "a\n\nb\n".utf8SplitNewlines()                        // 4 ranges, including empties
assert(lines.count == 4)
let words = "  hi  there  ".utf8SplitWhitespaces(skipEmpty: true) // ["hi", "there"]
assert(words.count == 2)
```

## Hashing and Checksums

`hash(seed:)` computes a fast 64-bit `UInt64` hash of the content, with an optional seed.

```swift
let h = "the quick brown fox".hash()
let seeded = "the quick brown fox".hash(seed: 42)
assert(h != seeded)  // a different seed yields a different hash
```

For data arriving in chunks, `Hasher` hashes incrementally.
`update(_:)` is chainable, `digest()` returns the `UInt64` without consuming the state, and `reset(seed:)` restarts it from the seed it is given.

```swift
let hasher = Hasher(seed: 0)
hasher.update("the quick ").update("brown fox")
let digest = hasher.digest()
assert(digest == "the quick brown fox".hash())
```

`sha256()` returns the SHA-256 digest of the content as a 32-byte `[UInt8]`.

```swift
let sum = "hello".sha256()  // [UInt8] of length 32
assert(sum.count == 32)
```

The streaming `SHA256` mirrors the incremental hasher.
`update(_:)` accepts either a string view or a `[UInt8]`, `digest()` returns the 32-byte digest, `hexdigest()` returns the 64-character lowercase hex string, and `reset()` restarts it.

```swift
let sha = SHA256()
sha.update("hello, ").update("world")
let hex = sha.hexdigest()  // 64-char hex string
assert(hex.count == 64)
```

## Devices and Capabilities

Every call runs on the CPU and dispatches to the best kernel of `Device.cpu.capabilitiesEnabled`, a `Capability` option set:

```swift
import StringZilla

// `enabled` is what dispatch uses: detected on this CPU AND compiled into the binary.
let cpu = Device.cpu
print(try cpu.capabilitiesEnabled)                 // like "serial,neon,neonaes,neonsha"
print(try cpu.capabilitiesEnabled.contains(.neon)) // `Capability` is an `OptionSet`

// The two raw axes, when you specifically mean one of them:
let onThisCpu = try cpu.capabilitiesDetected
let inThisBinary = try cpu.capabilitiesCompiled

// Prepare each thread that runs kernels:
try cpu.configureThread(cpu.capabilitiesEnabled)
```

- `capabilitiesDetected` is what the device can execute, from CPUID or HWCAP on the CPU.
- `capabilitiesCompiled` is what this binary contains for the device, from the ISA probes at build time and, on a GPU, the codes each unit carries.
- `capabilitiesEnabled` is what dispatch uses, both axes at once, and on the CPU always contains `.serial`.
- `configureThread(_:)` prepares the calling thread for the kernels of its argument, once per thread that runs them.

Reach for `capabilitiesEnabled` unless you specifically mean one of the raw axes.
`capabilitiesDetected` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.

A `Device` is the host CPU or one GPU of a runtime, named by that runtime's own ordinal:

```swift
let gpus = try Device.countDevices(.metal)     // zero without a Metal device
let gpu = try Device(kind: .metal, ordinal: 0) // throws past the last one
print(try gpu.capabilitiesEnabled)             // like "metal"
```

`configureThread(_:)` throws a `StringZilla.Error` on a GPU, which keeps no thread state of its own: this package only reports GPU capabilities.
`.cpus`, `.gpus` and `.any` group the CPU capabilities, the GPU ones, and all of them.
