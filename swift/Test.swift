/**
 *  @file swift/Test.swift
 *  @author Ash Vardanian
 *  @date January 21, 2024
 *  @brief Tests for the StringZilla Swift binding.
 */

import StringZilla
import Testing

#if canImport(ObjectiveC)
    import Foundation
#endif

/// Mixes ASCII with one astral codepoint, so runes and UTF-8 bytes disagree.
let greeting = "Hello, world! Welcome to StringZilla. 👋"

@Test func utf8Count() {
    #expect(greeting.utf8.count == 42)
    #expect(greeting.utf8Count() == greeting.unicodeScalars.count)
    #expect(greeting.utf8Count() == 39)
    #expect("".utf8Count() == 0)
    #expect("abc".utf8Count() == 3)
}

@Test func utf8Seek() throws {
    let mixed = "aé中𝄞b"  // 1, 2, 3, 4 and 1 bytes
    #expect((mixed.utf8Count(), mixed.utf8.count) == (5, 11))
    #expect(mixed.utf8Seek(0) == mixed.startIndex)
    #expect(mixed[try #require(mixed.utf8Seek(2))...] == "中𝄞b")
    #expect(mixed[try #require(mixed.utf8Seek(3))...] == "𝄞b")
    #expect(mixed[try #require(mixed.utf8Seek(4))...] == "b")
    #expect(mixed.utf8Seek(5) == nil)
    #expect(mixed.utf8Seek(99) == nil)
    #expect(mixed.utf8Seek(-1) == nil)
}

@Test func utf8SeekMatchesUnicodeScalars() {
    for (offset, position) in greeting.unicodeScalars.indices.enumerated() {
        #expect(greeting.utf8Seek(offset) == position.samePosition(in: greeting))
    }
}

/// One search over `greeting`, and the suffix it must land on.
struct Search: Sendable, CustomTestStringConvertible {
    let testDescription: String
    let suffix: String
    let find: @Sendable (String) -> String.Index?

    init(_ name: String, _ suffix: String, _ find: @escaping @Sendable (String) -> String.Index?) {
        self.testDescription = name
        self.suffix = suffix
        self.find = find
    }
}

@Test(arguments: [
    Search("first substring", "world! Welcome to StringZilla. 👋") { $0.find("world") },
    Search("last substring", "o StringZilla. 👋") { $0.rfind("o") },
    Search("first vowel", "ello, world! Welcome to StringZilla. 👋") { $0.findByteset("aeiou") },
    Search("last vowel", "a. 👋") { $0.rfindByteset("aeiou") },
    Search("first non-vowel", greeting) { $0.findNotByteset("aeiou") },
    Search("last non-vowel", "👋") { $0.rfindNotByteset("aeiou") },
])
func search(_ search: Search) throws {
    let index = try #require(search.find(greeting))
    #expect(greeting[index...] == search.suffix)
}

@Test func searchWithoutMatch() {
    #expect("aeiou".rfindNotByteset("aeiou") == nil)
}

#if canImport(ObjectiveC)
    /// A lazily bridged `NSString` keeps UTF-16 storage, so its UTF-8 views are not contiguous.
    @Test func nonContiguousStorage() throws {
        let bridged = NSString(string: greeting) as String
        try #require(bridged.utf8.withContiguousStorageIfAvailable { _ in true } == nil)
        #expect(bridged.utf8.hash() == greeting.hash())
        #expect(bridged[...].utf8.utf8Count() == greeting.utf8Count())
        let found = try #require(bridged.utf8.find("world".utf8))
        #expect(bridged.utf8.distance(from: bridged.utf8.startIndex, to: found) == 7)
    }
#endif

@Test func utf8UncasedFold() throws {
    #expect(try "Straße".utf8UncasedFold() == Array("strasse".utf8))
}

@Test func utf8UncasedSearch() throws {
    let haystack =
        "Die Temperaturschwankungen im kosmischen Mikrowellenhintergrund sind ein Maß von etwa 20 µK.\n"
        + "Typografisch sieht man auch: ein Maß von etwa 20 μK."
    let needle = "EIN MASS VON ETWA 20 μK"
    let first = try #require(haystack.utf8UncasedSearch(needle))
    #expect(haystack[first] == "ein Maß von etwa 20 µK")
    let rest = String(haystack[first.upperBound...])
    let second = try #require(try UTF8UncasedNeedle(needle).searchIn(rest))
    #expect(rest[second] == "ein Maß von etwa 20 μK")
}

@Test func utf8UncasedSearchEmptyNeedle() throws {
    let empty = "aé".startIndex ..< "aé".startIndex
    #expect("aé".utf8UncasedSearch("") == empty)
    #expect(try UTF8UncasedNeedle("").searchIn("aé") == empty)
}

@Test func hash() {
    let text = "Hello, world!"
    #expect(text.hash() == text.hash(seed: 0))
    #expect(text.hash() != 0)
    #expect(text.hash(seed: 0) != text.hash(seed: 123))
    #expect("StringZilla".hash(seed: 42) == "StringZilla".hash(seed: 42))
    #expect("StringZilla".hash() != "StringZillb".hash())
    #expect("Hello 世界".hash() != "Hello 👋".hash())
    #expect("".hash() == "".hash(seed: 0))
}

/// Hashes `chunks` in order with one streaming hasher.
func streamed(_ chunks: String..., seed: UInt64 = 0) -> UInt64 {
    let hasher = Hasher(seed: seed)
    for chunk in chunks { hasher.update(chunk) }
    return hasher.digest()
}

@Test func streamingHash() {
    #expect(streamed("Hello, world!") != 0)
    #expect(streamed("Hello, ", "world!") == streamed("Hello", ", world!"))
    #expect(streamed("Hello, world!") == streamed("Hello", ", world!"))
    #expect(streamed("", "test", "") == streamed("test"))
    #expect(streamed("test", seed: 0) != streamed("test", seed: 123))
    #expect(Hasher().update("Hello").update(", ").update("world!").digest() == streamed("Hello, world!"))
}

@Test func streamingHashReset() {
    let hasher = Hasher(seed: 42)
    hasher.update("first")
    let seeded = hasher.digest()
    hasher.reset(seed: 42)
    hasher.update("first")
    #expect(hasher.digest() == seeded)
    hasher.reset(seed: 123)
    hasher.update("first")
    #expect(hasher.digest() != seeded)
}

/// NIST test vectors.
let sha256Vectors = [
    ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
]

@Test(arguments: sha256Vectors)
func sha256(_ message: String, _ hex: String) {
    let hasher = SHA256().update(message)
    #expect(hasher.hexdigest() == hex)
    #expect(hasher.digest() == message.sha256())
}

@Test func sha256Streaming() {
    let hasher = SHA256().update("Hello, ").update("world!")
    #expect(hasher.digest() == "Hello, world!".sha256())
    hasher.reset()
    hasher.update("test")
    #expect(hasher.digest() == "test".sha256())
}

@Test func utf8WordbreaksTileInput() {
    let text = "Hello, world! 👋"
    let words = text.utf8Wordbreaks().map { String(text[$0]) }
    #expect(words.joined() == text)
    #expect(words.contains("Hello"))
    #expect(words.contains("world"))
    let long = String(repeating: "word ", count: 100)  // 200 segments, four 64-entry batches
    #expect(
        long.utf8Wordbreaks().map { String(long[$0]) } == Array(repeating: ["word", " "], count: 100).flatMap { $0 }
    )
}

/// One split of `text`, and the segments it must produce.
struct Split: Sendable, CustomTestStringConvertible {
    let testDescription: String
    let text: String
    let segments: [String]
    let split: @Sendable (String) -> [Range<String.Index>]

    init(
        _ name: String,
        _ text: String,
        _ segments: [String],
        _ split: @escaping @Sendable (String) -> [Range<String.Index>]
    ) {
        self.testDescription = name
        self.text = text
        self.segments = segments
        self.split = split
    }
}

@Test(arguments: [
    Split("lines keep empty gaps", "a\n\nb\n", ["a", "", "b", ""]) { $0.utf8SplitNewlines() },
    Split("lines skip empty gaps", "a\n\nb\n", ["a", "b"]) { $0.utf8SplitNewlines(skipEmpty: true) },
    Split("CR LF is one delimiter", "a\r\nb", ["a", "b"]) { $0.utf8SplitNewlines() },
    Split("lines without a trailing newline", "a\nb", ["a", "b"]) { $0.utf8SplitNewlines() },
    Split("an empty text is one empty line", "", [""]) { $0.utf8SplitNewlines() },
    Split("an empty text has no non-empty lines", "", []) { $0.utf8SplitNewlines(skipEmpty: true) },
    Split(
        "lines across delimiter batches",
        String(repeating: "a\n", count: 100),
        Array(repeating: "a", count: 100) + [""]
    ) {
        $0.utf8SplitNewlines()
    },
    Split("tokens keep empty gaps", "  hi  ", ["", "", "hi", "", ""]) { $0.utf8SplitWhitespaces() },
    Split("tokens skip empty gaps", "  hi  ", ["hi"]) { $0.utf8SplitWhitespaces(skipEmpty: true) },
    Split("spaces, tabs and newlines all separate", "the quick\tbrown\nfox", ["the", "quick", "brown", "fox"]) {
        $0.utf8SplitWhitespaces(skipEmpty: true)
    },
    Split("U+3000 separates as one 3-byte codepoint", "a\u{3000}b", ["a", "b"]) {
        $0.utf8SplitWhitespaces(skipEmpty: true)
    },
])
func split(_ row: Split) {
    #expect(row.split(row.text).map { String(row.text[$0]) } == row.segments)
}

@Test func byteOrder() {
    #expect("apple".order("banana") == .less)
    #expect("banana".order("apple") == .greater)
    #expect("apple".order("apple") == .equal)
    #expect("app".order("apple") == .less)  // a prefix orders before its extensions
}

@Test func equals() {
    #expect("StringZilla".equal("StringZilla"))
    #expect(!"StringZilla".equal("StringZillb"))
    #expect(!"String".equal("StringZilla"))  // a shared prefix is not enough
}

@Test func utf8UncasedOrder() {
    #expect("HELLO".utf8UncasedOrder("hello") == .equal)
    #expect("Straße".utf8UncasedOrder("STRASSE") == .equal)  // ß folds to "ss"
    #expect("apple".utf8UncasedOrder("BANANA") == .less)
}

/// Text, form, and the bytes it normalizes to.
let normalizations: [(String, NormalForm, String)] = [
    ("e\u{0301}", .nfc, "\u{00E9}"),
    ("\u{00E9}", .nfd, "e\u{0301}"),
    ("", .nfc, ""),
    ("", .nfd, ""),
]

@Test(arguments: normalizations)
func normalize(_ text: String, _ form: NormalForm, _ normalized: String) throws {
    // Bytes, since `String` equality already treats canonical equivalents as equal.
    #expect(try text.utf8Normalize(form) == Array(normalized.utf8))
}

/// Text, form, and whether the text is already in that form.
let normalizationChecks: [(String, NormalForm, Bool)] = [
    ("\u{00E9}", .nfc, true),
    ("e\u{0301}", .nfc, false),
    ("e\u{0301}", .nfd, true),
    ("\u{00E9}", .nfd, false),
    ("hello", .nfc, true),
    ("hello", .nfd, true),
    ("", .nfc, true),
]

@Test(arguments: normalizationChecks)
func detectNormalization(_ text: String, _ form: NormalForm, _ isNormalized: Bool) {
    #expect((text.utf8FindDenormalized(form) == nil) == isNormalized)
}

@Test func capabilities() throws {
    let cpu = Device.cpu
    let enabled = try cpu.capabilitiesEnabled
    let names: [(Capability, String)] = [
        (.serial, "serial"), (.westmere, "westmere"), (.goldmont, "goldmont"), (.haswell, "haswell"),
        (.skylake, "skylake"), (.iceLake, "icelake"), (.neon, "neon"), (.neonAES, "neonaes"), (.neonSHA, "neonsha"),
        (.sve, "sve"), (.sve2, "sve2"), (.sve2AES, "sve2aes"), (.rvv, "rvv"), (.rvvCrypto, "rvvcrypto"),
        (.v128, "v128"), (.v128Relaxed, "v128relaxed"), (.loongsonASX, "loongsonasx"), (.powerVSX, "powervsx"),
        (.cuda, "cuda"), (.ampere, "ampere"), (.hopper, "hopper"), (.blackwell, "blackwell"), (.rocm, "rocm"),
        (.cdna3, "cdna3"), (.cdna4, "cdna4"), (.cdna5, "cdna5"), (.metal, "metal"),
    ]
    for (capability, name) in names { #expect(capability.description == name) }
    #expect(Capability.cpus.union(.gpus).isSubset(of: .any))
    #expect(Capability.cpus.intersection(.gpus).isEmpty)
    #expect(enabled.contains(.serial))
    #expect(enabled.isSubset(of: try cpu.capabilitiesDetected.intersection(cpu.capabilitiesCompiled)))
    try cpu.configureThread(enabled)
    if let gpu = try? Device(kind: .metal, ordinal: 0) {
        #expect(throws: StringZilla.Error.self) { try gpu.configureThread(.any) }
    }
    #expect(try Device.countDevices(.cpu) == 1)
    #expect(throws: StringZilla.Error.self) { try Device(kind: .cpu, ordinal: 1) }
    for kind in [DeviceKind.cuda, .rocm, .metal] {
        let count = try Device.countDevices(kind)
        #expect(throws: StringZilla.Error.self) { try Device(kind: kind, ordinal: count) }
    }
}
