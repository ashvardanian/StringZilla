/**
 *  @file test/main.js
 *  @author Ash Vardanian
 *  @date September 23, 2023
 *  @brief Tests for StringZilla in JavaScript, the same over the addon and every WASM module.
 *
 *  `STRINGZILLA_RUNTIME` picks what they run over, and a browser takes it from the page's URL:
 *
 *  - `native`, the default - the `stringzilla` package.
 *  - `wasm` and `wasm-extended` - the entries that load the best module on import.
 *  - `wasm32-serial`, `wasm32-v128`, `wasm32-v128relaxed` and `wasm64-v128relaxed` - one module.
 */

import { test } from "node:test";
import { strict as assert } from "node:assert";

const runtime =
    globalThis.process?.env.STRINGZILLA_RUNTIME ??
    new URLSearchParams(globalThis.location?.search).get("runtime") ??
    "native";

async function loadStringZilla() {
    switch (runtime) {
        case "native":
            return import("stringzilla");
        case "wasm":
            return import("stringzilla/wasm");
        case "wasm-extended":
            return import("stringzilla/wasm-extended");
        default: {
            const wrapper =
                await import("../javascript/dist/esm/stringzilla-wasm.js");
            const { default: StringZillaModule } = await import(
                `stringzilla/${runtime}`
            );
            wrapper.initWASM(await StringZillaModule());
            return wrapper;
        }
    }
}

const stringzilla = await loadStringZilla();
const isNative = runtime === "native";

/** The UTF-8 bytes of a JavaScript string. */
function encode(text) {
    return new TextEncoder().encode(text);
}

/** The JavaScript string of UTF-8 bytes, copied as browsers refuse to decode shared memory. */
function decode(bytes) {
    return new TextDecoder().decode(bytes.slice());
}

test("Named Exports Only", () => {
    assert.equal("default" in stringzilla, false);
});

test("Find - Present, Missing, and Empty Needles", () => {
    const haystack = encode("hello world, hello john");
    assert.equal(stringzilla.find(haystack, encode("hello")), 0);
    assert.equal(stringzilla.rfind(haystack, encode("hello")), 13);
    assert.equal(stringzilla.find(haystack, encode("xyz")), -1);
    assert.equal(stringzilla.rfind(haystack, encode("xyz")), -1);

    // An empty needle matches at the start or the end, even of an empty haystack
    const empty = encode("");
    assert.equal(stringzilla.find(haystack, empty), 0);
    assert.equal(stringzilla.rfind(haystack, empty), haystack.length);
    assert.equal(stringzilla.find(empty, haystack), -1);
    assert.equal(stringzilla.rfind(empty, haystack), -1);
    assert.equal(stringzilla.find(empty, empty), 0);
});

test("Find - Pattern at Boundaries", () => {
    const haystack = encode("abcdefghijk");
    assert.equal(stringzilla.find(haystack, encode("abc")), 0);
    assert.equal(stringzilla.find(haystack, encode("ijk")), 8);
    assert.equal(stringzilla.rfind(haystack, encode("ijk")), 8);
    assert.equal(stringzilla.find(haystack, haystack), 0);
});

test("Find - Multi-byte Characters Match by Bytes", () => {
    assert.equal(
        stringzilla.find(encode("Hello 世界 World"), encode("世界")),
        6,
    );
    assert.equal(stringzilla.find(encode("Hello 👋 World"), encode("👋")), 6);
});

test("Count - Occurrences With and Without Overlap", () => {
    assert.equal(stringzilla.count(encode("hello world"), encode("world")), 1);
    assert.equal(
        stringzilla.count(
            encode("hello world, hello John"),
            encode("hello"),
            false,
        ),
        2,
    );
    assert.equal(
        stringzilla.count(encode("abababab"), encode("aba"), false),
        2,
    );
    assert.equal(stringzilla.count(encode("abababab"), encode("aba"), true), 3);
    assert.equal(
        stringzilla.count(encode("aaaaaaaaaa"), encode("aa"), false),
        5,
    );
    assert.equal(
        stringzilla.count(encode("aaaaaaaaaa"), encode("aa"), true),
        9,
    );

    // An empty needle matches at every offset, the end included
    assert.equal(stringzilla.count(encode(""), encode("")), 1);
    assert.equal(stringzilla.count(encode("hello"), encode("")), 6);
    assert.equal(stringzilla.count(encode("hello"), encode(""), true), 6);
});

test("Find Byte - Values, Boundaries, and Refusals", () => {
    const haystack = encode("hello world");
    assert.equal(stringzilla.findByte(haystack, 0x6f), 4);
    assert.equal(stringzilla.rfindByte(haystack, 0x6f), 7);

    const boundaries = Uint8Array.of(0, 127, 128, 255);
    assert.equal(stringzilla.findByte(boundaries, 0), 0);
    assert.equal(stringzilla.findByte(boundaries, 127), 1);
    assert.equal(stringzilla.findByte(boundaries, 128), 2);
    assert.equal(stringzilla.findByte(boundaries, 255), 3);
    assert.equal(stringzilla.findByte(boundaries, 1), -1);
    for (const byte of [-1, 256, 1.5, NaN, undefined])
        assert.throws(() => stringzilla.findByte(boundaries, byte), RangeError);
});

test("Find Byte From - Sets, Empty, Full, and Repeated", () => {
    assert.equal(
        stringzilla.findByteset(encode("hello world"), encode("aeiou")),
        1,
    );
    assert.equal(
        stringzilla.rfindByteset(encode("hello world"), encode("aeiou")),
        7,
    );

    const digits = encode("1234567890");
    assert.equal(stringzilla.findByteset(digits, encode("")), -1);
    assert.equal(
        stringzilla.findByteset(
            digits,
            Uint8Array.from({ length: 256 }, (_, byte) => byte),
        ),
        0,
    );
    assert.equal(stringzilla.findByteset(digits, encode("2222")), 1);
    assert.equal(
        stringzilla.findByteset(Uint8Array.of(1, 255), Uint8Array.of(255)),
        1,
    );
});

test("Equal and Compare", () => {
    assert.equal(stringzilla.equal(encode("hello"), encode("hello")), true);
    assert.equal(stringzilla.equal(encode("hello"), encode("world")), false);
    assert.equal(stringzilla.equal(encode("hello"), encode("hell")), false);
    assert.equal(stringzilla.equal(encode(""), encode("")), true);

    assert.equal(stringzilla.order(encode("abc"), encode("abc")), 0);
    assert.equal(stringzilla.order(encode("abc"), encode("def")), -1);
    assert.equal(stringzilla.order(encode("def"), encode("abc")), 1);
    assert.equal(stringzilla.order(encode("ab"), encode("abc")), -1);
    assert.equal(stringzilla.order(encode(""), encode("")), 0);
    assert.equal(stringzilla.order(encode(""), encode("a")), -1);
    assert.equal(
        stringzilla.order(Uint8Array.of(0, 1, 2), Uint8Array.of(0, 1, 3)),
        -1,
    );
});

test("Byte Sum", () => {
    assert.equal(stringzilla.bytesum(Uint8Array.of(1, 2, 3, 4, 5)), 15);
    assert.equal(stringzilla.bytesum(encode("")), 0);
    assert.equal(
        stringzilla.bytesum(new Uint8Array(100000).fill(255)),
        25500000,
    );
});

test("Binary Data Handling", () => {
    const binary = Uint8Array.of(0, 1, 2, 0, 3, 0);
    assert.equal(stringzilla.find(binary, Uint8Array.of(0)), 0);
    assert.equal(stringzilla.rfind(binary, Uint8Array.of(0)), 5);
    assert.equal(stringzilla.count(binary, Uint8Array.of(0)), 3);

    const large = Uint8Array.from(
        { length: 100000 },
        (_, index) => index % 256,
    );
    assert.equal(stringzilla.count(large, Uint8Array.of(0, 1, 2, 3)), 391);
});

test("Hash - The Same on Every Runtime", () => {
    assert.equal(stringzilla.hash(encode("hello world")), 3402305788394739514n);
    assert.equal(
        stringzilla.hash(encode("hello world"), 42n),
        13213302946080558896n,
    );
    assert.equal(
        stringzilla.hash(encode("a".repeat(1000))),
        9003081647535174695n,
    );
});

test("Hash - Seeds", () => {
    const bytes = encode("hello world");
    assert.notEqual(stringzilla.hash(bytes, 0n), stringzilla.hash(bytes, 123n));
    assert.equal(stringzilla.hash(bytes, 123), stringzilla.hash(bytes, 123n));
    assert.equal(
        new stringzilla.Hasher(123).update(bytes).digest(),
        stringzilla.hash(bytes, 123n),
    );
    for (const seed of [-1, 1.5, 2n ** 64n, 2 ** 64, "1"]) {
        assert.throws(() => stringzilla.hash(bytes, seed), RangeError);
        assert.throws(() => new stringzilla.Hasher(seed), RangeError);
    }
});

test("Hasher - Chunks Match a Single Call", () => {
    const bytes = encode("ab".repeat(500));
    const hasher = new stringzilla.Hasher(7n);
    for (const cuts of [[1000], [100, 500, 1000], [3, 300, 1000]]) {
        let start = 0;
        for (const end of cuts)
            hasher.update(bytes.subarray(start, (start = end)));
        assert.equal(hasher.digest(), stringzilla.hash(bytes, 7n));
        assert.equal(hasher.reset(), hasher);
    }
    assert.equal(hasher.digest(), stringzilla.hash(encode(""), 7n));
});

test("SHA-256 - Test Vectors and Chunks", () => {
    // NIST test vectors
    const vectors = {
        "": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        abc: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };
    const hasher = new stringzilla.SHA256();
    for (const [text, hexadecimal] of Object.entries(vectors)) {
        const digest = stringzilla.sha256(encode(text));
        assert.equal(digest.length, 32);
        for (const byte of encode(text)) hasher.update(Uint8Array.of(byte));
        assert.equal(stringzilla.equal(hasher.digest(), digest), true);
        assert.equal(hasher.hexdigest(), hexadecimal);
        assert.equal(hasher.reset(), hasher);
    }
});

test("UTF-8 Case Fold - Sharp S and Ligature", () => {
    assert.equal(
        decode(stringzilla.utf8UncasedFold(encode("Straße"))),
        "strasse",
    );
    assert.equal(
        decode(stringzilla.utf8UncasedFold(encode("ofﬁce"))),
        "office",
    ); // contains U+FB01
    assert.equal(stringzilla.utf8UncasedFold(encode("")).length, 0);
});

test("UTF-8 Uncased Find - Full Case Folding", () => {
    const haystack = encode(
        "Die Temperaturschwankungen im kosmischen Mikrowellenhintergrund sind ein Maß von etwa 20 µK.\n" +
            "Typografisch sieht man auch: ein Maß von etwa 20 μK.",
    );
    const needle = encode("EIN MASS VON ETWA 20 μK");
    const prepared = new stringzilla.UTF8UncasedNeedle(needle);

    const first = stringzilla.utf8UncasedSearch(haystack, needle);
    const end = first.offset + first.length;
    assert.equal(
        decode(haystack.subarray(first.offset, end)),
        "ein Maß von etwa 20 µK",
    );
    assert.deepEqual(prepared.searchIn(haystack), first);

    const rest = haystack.subarray(end);
    const second = stringzilla.utf8UncasedSearch(rest, needle);
    assert.equal(
        decode(rest.subarray(second.offset, second.offset + second.length)),
        "ein Maß von etwa 20 μK",
    );
    assert.deepEqual(prepared.searchIn(rest), second);

    assert.deepEqual(stringzilla.utf8UncasedSearch(haystack, encode("xyz")), {
        offset: -1,
        length: 0,
    });
    assert.deepEqual(prepared.searchIn(encode("")), { offset: -1, length: 0 });

    // The needle keeps its own copy, so later writes to its source cannot reach it
    needle.fill(0x20);
    assert.deepEqual(prepared.searchIn(haystack), first);

    // An empty needle matches at the start with zero length, like the one-shot search
    const empty = { offset: 0, length: 0 };
    assert.deepEqual(
        new stringzilla.UTF8UncasedNeedle(encode("")).searchIn(haystack),
        empty,
    );
    assert.deepEqual(
        stringzilla.utf8UncasedSearch(haystack, encode("")),
        empty,
    );
});

test("UTF-8 Codepoints - Count and Seek", () => {
    const text = encode("a世👋b");
    assert.equal(stringzilla.utf8Count(text), 4);
    assert.equal(stringzilla.utf8Seek(text, 0), 0);
    assert.equal(stringzilla.utf8Seek(text, 2), 4);
    assert.equal(stringzilla.utf8Seek(text, 3), 8);
    assert.equal(stringzilla.utf8Seek(text, 5), -1);
    assert.equal(stringzilla.utf8Seek(text, 2 ** 40), -1);
    for (const index of [-1, 0.5, NaN, 2 ** 53])
        assert.throws(() => stringzilla.utf8Seek(text, index), RangeError);
});

test("UTF-8 Normalization - Every Form Matches JavaScript's", () => {
    const { NormalForm, utf8Normalize, utf8FindDenormalized } = stringzilla;
    const sample = "Ångström: ﬁt ½ ℕ 가각 cafe\u0301 caf\u00e9";
    for (const [name, form] of Object.entries(NormalForm)) {
        const normalized = utf8Normalize(encode(sample), form);
        assert.equal(decode(normalized), sample.normalize(name));
        assert.equal(utf8FindDenormalized(normalized, form), -1);
    }
    assert.equal(utf8FindDenormalized(encode("cafe\u0301"), NormalForm.NFC), 4);
    assert.equal(utf8Normalize(encode(""), NormalForm.NFC).length, 0);
    for (const form of [-1, 4, 0.5, undefined]) {
        assert.throws(() => utf8Normalize(encode("a"), form), RangeError);
        assert.throws(
            () => utf8FindDenormalized(encode("a"), form),
            RangeError,
        );
    }
});

test("UTF-8 Validation - Malformed Input Throws on Request", () => {
    const { NormalForm } = stringzilla;
    const malformed = Uint8Array.of(0x61, 0xff);
    const valid = encode("a");
    for (const attempt of [
        () => stringzilla.utf8UncasedFold(malformed, true),
        () => stringzilla.utf8UncasedSearch(malformed, valid, true),
        () => stringzilla.utf8UncasedSearch(valid, malformed, true),
        () => new stringzilla.UTF8UncasedNeedle(malformed, true),
        () =>
            new stringzilla.UTF8UncasedNeedle(valid).searchIn(malformed, true),
        () => stringzilla.utf8Normalize(malformed, NormalForm.NFC, true),
        () => new stringzilla.UTF8Wordbreaks(malformed, true),
    ])
        assert.throws(attempt, /not valid UTF-8/);
    assert.equal(decode(stringzilla.utf8UncasedFold(encode("Ä"), true)), "ä");
});

test("UTF-8 Segmentation - Words, Graphemes, Sentences, Linebreaks", () => {
    const { UTF8Wordbreaks, UTF8Graphemes, UTF8Sentences, UTF8Linebreaks } =
        stringzilla;
    const text = encode("Hello world! Пример текста.");
    const words = [
        "Hello",
        " ",
        "world",
        "!",
        " ",
        "Пример",
        " ",
        "текста",
        ".",
    ];
    assert.deepEqual([...new UTF8Wordbreaks(text)].map(decode), words);
    assert.deepEqual([...new UTF8Sentences(text)].map(decode), [
        "Hello world! ",
        "Пример текста.",
    ]);
    assert.deepEqual(
        [...new UTF8Linebreaks(encode("one two\nthree"))].map(decode),
        ["one ", "two\n", "three"],
    );

    // A ZWJ family emoji is a single grapheme cluster
    assert.deepEqual([...new UTF8Graphemes(encode("a👩‍👩‍👧‍👦b"))].map(decode), [
        "a",
        "👩‍👩‍👧‍👦",
        "b",
    ]);

    // Segments are views of the source
    const source = encode("live view");
    const first = new UTF8Wordbreaks(source).next().value;
    source[0] = "L".charCodeAt(0);
    assert.equal(decode(first), "Live");
    assert.equal(first.buffer, source.buffer);

    // Empty input yields nothing, and an exhausted segmenter stays exhausted
    assert.deepEqual([...new UTF8Wordbreaks(encode(""))], []);
    const segmenter = new UTF8Graphemes(encode("ab"));
    assert.equal(segmenter[Symbol.iterator](), segmenter);
    assert.equal([...segmenter].length, 2);
    assert.equal(segmenter.next().done, true);
});

test("UTF-8 Segmentation - Refill Beyond One Batch of 64 Segments", () => {
    const count = 300;
    const text = Array.from({ length: count }, (_, index) => `w${index}`).join(
        " ",
    );
    const words = [...new stringzilla.UTF8Wordbreaks(encode(text))].map(decode);
    assert.equal(words.length, 2 * count - 1); // words interleaved with single spaces
    assert.equal(words.join(""), text);
});

test("Strings - Encoded From JavaScript Strings and Bytes", () => {
    const { Strings } = stringzilla;
    const texts = ["hello", "", "世界", "\ud800"];
    const strings = Strings.from([...texts, encode("bytes")]);
    assert.equal(strings.count, 5);
    // A lone surrogate has no UTF-8, so it becomes the replacement character
    assert.deepEqual([...strings].map(decode), [
        "hello",
        "",
        "世界",
        "\ufffd",
        "bytes",
    ]);
    assert.deepEqual(
        Array.from(strings.offsets, Number),
        [0, 5, 5, 11, 14, 19],
    );
    assert.equal(strings.bytes.length, 19);

    assert.equal(decode(strings.at(-1)), "bytes");
    assert.equal(stringzilla.find(strings.at(-1), encode("tes")), 2);
    for (const index of [5, -6, 0.5, undefined])
        assert.throws(() => strings.at(index), RangeError);

    assert.equal(Strings.from([]).count, 0);
    assert.equal(Strings.from(new Set(["a", "b"])).count, 2);
    assert.throws(() => Strings.from([1]), TypeError);
});

test("Strings - An Arrow Tape of Any Offsets", () => {
    const { Strings } = stringzilla;
    const bytes = encode("helloworld");
    for (const offsets of [
        Int32Array.of(0, 5, 10),
        Uint32Array.of(0, 5, 10),
        BigInt64Array.of(0n, 5n, 10n),
        BigUint64Array.of(0n, 5n, 10n),
    ]) {
        const strings = new Strings(bytes, offsets);
        assert.deepEqual([...strings].map(decode), ["hello", "world"]);
        assert.deepEqual(Array.from(strings.offsets), Array.from(offsets));
        // Node adopts the tape in place, and WASM reads its own copy
        assert.equal(strings.at(0).buffer === bytes.buffer, isNative);
        assert.equal(strings.offsets.buffer === offsets.buffer, isNative);
    }

    // A slice of a column starts past the first byte
    assert.deepEqual(
        [...new Strings(bytes, Int32Array.of(5, 10))].map(decode),
        ["world"],
    );

    // The bytes of one tape make another without a copy, but offsets cut from its view are copied
    const strings = Strings.from(["hello", "world"]);
    const slice = new Strings(strings.bytes, strings.offsets.subarray(1));
    assert.equal(decode(slice.at(0)), "world");
    assert.equal(slice.at(0).byteOffset, strings.at(1).byteOffset);
    const cut = strings.offsets.subarray(1).byteOffset;
    assert.equal(slice.offsets.byteOffset === cut, isNative);

    assert.throws(() => new Strings(bytes, Int32Array.of(0, 11)), RangeError);
    assert.throws(() => new Strings(bytes, Int32Array.of(-1, 5)), RangeError);
    assert.throws(() => new Strings(bytes, Int32Array.of()), RangeError);
    assert.throws(() => new Strings(bytes, [0, 5]), TypeError);
    assert.throws(() => new Strings("hello", Int32Array.of(0, 5)), TypeError);
});

test("Inputs - Only Attached Byte Arrays", () => {
    const bytes = encode("hello");
    for (const refused of [
        "hello",
        [104],
        new Float32Array(2),
        new ArrayBuffer(5),
        null,
        undefined,
    ]) {
        assert.throws(() => stringzilla.find(refused, bytes), TypeError);
        assert.throws(() => stringzilla.find(bytes, refused), TypeError);
        assert.throws(() => stringzilla.hash(refused), TypeError);
        assert.throws(() => new stringzilla.UTF8Wordbreaks(refused), TypeError);
    }

    // A detached array reads as empty, and an empty needle would match
    const segments = new stringzilla.UTF8Wordbreaks(bytes);
    structuredClone(bytes.buffer, { transfer: [bytes.buffer] });
    assert.throws(() => stringzilla.find(encode("hello"), bytes), TypeError);
    assert.throws(() => stringzilla.find(bytes, encode("hello")), TypeError);
    assert.throws(() => segments.next(), TypeError);
});

test("Memory - Views From Before a Growth Throw", () => {
    const { Strings } = stringzilla;
    const strings = Strings.from(["hello world", "world"]);
    const [haystack, needle] = strings;
    const segments = new stringzilla.UTF8Wordbreaks(haystack);
    assert.equal(decode(segments.next().value), "hello");
    assert.equal(stringzilla.find(haystack, needle), 6);

    // Three times 32 MB outgrow a module, while memory outside of WASM never moves
    const large = new Uint8Array(32 << 20);
    const others = [1, 2, 3].map(
        () => new Strings(large, Uint32Array.of(0, large.length)),
    );
    if (isNative) assert.equal(stringzilla.find(haystack, needle), 6);
    else {
        assert.throws(
            () => stringzilla.find(haystack, encode("world")),
            TypeError,
        );
        assert.throws(
            () => stringzilla.find(encode("hello world"), needle),
            TypeError,
        );
        assert.throws(() => stringzilla.count(haystack, needle), TypeError);
        assert.throws(() => stringzilla.hash(haystack), TypeError);
        assert.throws(
            () => stringzilla.findByteset(encode("hello"), needle),
            TypeError,
        );
        assert.throws(() => Strings.from([haystack]), TypeError);
        assert.throws(() => segments.next(), TypeError);
        for (const other of others) other.dispose();
    }
    assert.equal(stringzilla.find(strings.at(0), strings.at(1)), 6);
});

test("Memory - Growth During a Call", { skip: isNative }, () => {
    // Each copy below outgrows the memory after the view of it was taken
    const { Strings } = stringzilla;
    const strings = Strings.from(["ab", "b"]);
    const large = new Uint8Array(160 << 20);
    large.set(encode("ab"), large.length - 2);
    assert.equal(stringzilla.find(large, strings.at(0)), large.length - 2);
    const joined = Strings.from([
        strings.at(0),
        new Uint8Array(400 << 20),
        strings.at(1),
    ]);
    assert.equal(decode(joined.at(0)) + decode(joined.at(2)), "abb");
    joined.dispose();

    const runes = new stringzilla.LevenshteinEngine(Strings.from(["ab"]), {
        symbol: "runes",
    });
    const out = new stringzilla.SizeArray(150 << 20);
    const distances = runes.distances(strings, { out });
    assert.deepEqual(numbers(distances.subarray(0, 2)), [0, 1]);
});

test("Memory - Calls Free What They Copy", { skip: isNative }, () => {
    const { Strings } = stringzilla;
    const haystack = new Uint8Array(8 << 20);
    const malformed = new Uint8Array(1 << 20).fill(0xff);
    const needles = Strings.from(
        Array.from({ length: 1000 }, (_, index) => `needle ${index}`),
    );
    const texts = Strings.from(
        Array.from({ length: 10000 }, (_, index) => `needle ${index}`),
    );
    const engine = new stringzilla.SubstringsEngine(needles);
    const calls = [
        () => stringzilla.find(haystack, encode("missing")),
        () => stringzilla.hash(haystack),
        () => stringzilla.utf8UncasedFold(haystack.subarray(0, 1 << 20)),
        () => Strings.from([haystack]).dispose(),
        () => new Strings(haystack, Uint32Array.of(0, 5)).dispose(),
        () => new stringzilla.UTF8UncasedNeedle(haystack).dispose(),
        () => new stringzilla.UTF8Wordbreaks(haystack).dispose(),
        () => new stringzilla.SubstringsEngine(needles).dispose(),
        () => engine.counts(texts),
        () => engine.search(texts),
        () =>
            assert.throws(
                () => stringzilla.utf8UncasedFold(malformed, true),
                /not valid UTF-8/,
            ),
    ];
    for (const call of calls) call();
    // The memory never shrinks, so a view stays fresh as long as nothing outgrows it
    const view = Strings.from(["hello"]).at(0);
    for (let round = 0; round !== 100; ++round)
        for (const call of calls) call();
    assert.equal(stringzilla.find(view, encode("llo")), 2);
});

test("Memory - Disposed Owners Throw", { skip: isNative }, () => {
    const strings = stringzilla.Strings.from(["hello"]);
    const needle = new stringzilla.UTF8UncasedNeedle(encode("hello"));
    const engine = new stringzilla.RegexEngine(strings);
    for (const owner of [strings, needle, engine, strings, needle, engine])
        owner.dispose();
    assert.throws(
        () => engine.counts(stringzilla.Strings.from(["hello"])),
        /disposed/,
    );
    assert.throws(() => strings.at(0), /disposed/);
    assert.throws(() => needle.searchIn(encode("hello")), /disposed/);
});

/** The items of a typed array as plain numbers, the same for either width of a size. */
function numbers(array) {
    return Array.from(array, Number);
}

/** Texts long and uneven enough for every thread to take some, and as many matches. */
const batch = Array.from({ length: 1009 }, (_, index) =>
    (index % 3 ? "kitten 12 " : "sat ").repeat(index % 11),
);

/** Every batch verb over one of each engine, by name. */
function batchVerbs() {
    const { Strings } = stringzilla;
    const words = Strings.from(["kitten", "sitting", "sat"]);
    const levenshtein = new stringzilla.LevenshteinEngine(words);
    const ngrams = new stringzilla.NgramsEngine(words, [2, 3]);
    const substrings = new stringzilla.SubstringsEngine(words, {
        overlapPolicy: "leftmost-longest",
    });
    const regex = new stringzilla.RegexEngine(
        Strings.from(["([0-9])([0-9]+)", "k[a-z]+"]),
    );
    const subdocuments = new stringzilla.SubdocumentsEngine(
        Strings.from(["$..name", "$[1]"]),
    );
    const documents = (texts) =>
        Strings.from(
            Array.from(texts, (text) => `[{"name": 1}, "${decode(text)}"]`),
        );
    const weights = Float32Array.of(1, 2, 3);
    const digits = Strings.from(["<$2$1>", ""]);
    return {
        distances: (texts, options) => levenshtein.distances(texts, options),
        overlaps: (texts, options) => ngrams.overlaps(texts, options),
        sketches: (texts, options) => ngrams.sketches(texts, 32, options),
        "substrings contains": (texts, options) =>
            substrings.contains(texts, options),
        "substrings counts": (texts, options) =>
            substrings.counts(texts, options),
        "substrings search": (texts, options) =>
            substrings.search(texts, options),
        "substrings replace": (texts, options) =>
            substrings.replace(texts, words, options),
        bm25Scores: (texts, options) =>
            substrings.bm25Scores(texts, weights, {
                averageDocumentLength: 30,
                ...options,
            }),
        "regex contains": (texts, options) => regex.contains(texts, options),
        "regex counts": (texts, options) => regex.counts(texts, options),
        "regex search": (texts, options) => regex.search(texts, options),
        "regex replace": (texts, options) =>
            regex.replace(texts, digits, options),
        "regex extract": (texts, options) => regex.extract(texts, 0, options),
        "subdocuments contains": (texts, options) =>
            subdocuments.contains(documents(texts), options),
        "subdocuments counts": (texts, options) =>
            subdocuments.counts(documents(texts), options),
        "subdocuments search": (texts, options) =>
            subdocuments.search(documents(texts), options),
    };
}

/** The outputs of a verb, one array or two under their names. */
function outputsOf(result) {
    return ArrayBuffer.isView(result) ? { out: result } : result;
}

test("Levenshtein Engine - Distances", () => {
    const { LevenshteinEngine, SizeArray, Strings } = stringzilla;
    const engine = new LevenshteinEngine(Strings.from(["kitten", "héllo"]));
    const candidates = Strings.from(["sitting", "hello", ""]);
    assert.equal(engine.count, 2);
    assert.ok(engine.byteLength > 0);
    assert.equal(
        engine.capabilities & stringzilla.Capability.cpus,
        engine.capabilities,
    );
    assert.deepEqual(numbers(engine.distances(candidates)), [3, 6, 6, 7, 2, 6]);
    assert.deepEqual(
        numbers(engine.distances(candidates, { bound: 2 })),
        [3, 3, 3, 3, 2, 3],
    );

    const runes = new LevenshteinEngine(Strings.from(["héllo"]), {
        symbol: "runes",
    });
    const order = SizeArray.from(
        engine.distances(candidates).constructor === BigUint64Array
            ? [2n, 0n, 1n]
            : [2, 0, 1],
    );
    assert.deepEqual(
        numbers(runes.distances(candidates, { order })),
        [7, 1, 5],
    );
    order[0] = order[2] = SizeArray === BigUint64Array ? 3n : 3;
    assert.throws(() => runes.distances(candidates, { order }), RangeError);
    assert.throws(() => runes.distances(candidates, { bound: -1 }), RangeError);
    assert.throws(() => runes.distances(["hello"]), TypeError);
    if (SizeArray === Uint32Array)
        assert.throws(
            () => runes.distances(candidates, { bound: 2 ** 32 }),
            RangeError,
        );
    assert.throws(
        () => new LevenshteinEngine(candidates, { symbol: "words" }),
        TypeError,
    );
});

test("N-grams Engine - Overlaps and Sketches", () => {
    const { NgramsEngine, Strings } = stringzilla;
    const engine = new NgramsEngine(Strings.from(["abcdef"]), [3, 4]);
    assert.deepEqual(
        [...engine.overlaps(Strings.from(["abcdefg", "abcd", "xyz"]))],
        [1, 1, 0.5, Math.fround(1 / 3), 0, 0],
    );
    assert.deepEqual(
        [...engine.overlaps(Strings.from(["abcd"]), { radius: 0 })],
        [0, 0],
    );

    const sketches = new NgramsEngine(Strings.from([]), [4]).sketches(
        Strings.from(["hello world", "hello world", "something else"]),
        64,
    );
    const rows = [0, 1, 2].map((row) => [
        ...sketches.subarray(row * 64, (row + 1) * 64),
    ]);
    assert.deepEqual(rows[0], rows[1]);
    if (stringzilla.SizeArray === Uint32Array)
        assert.throws(
            () => new NgramsEngine(Strings.from([]), [2 ** 32 + 3]),
            RangeError,
        );
    assert.ok(rows[0].some((slot, index) => slot !== rows[2][index]));
    assert.throws(() => new NgramsEngine(Strings.from([]), []));
    assert.throws(() => new NgramsEngine(Strings.from([]), [1.5]), RangeError);
});

test("Substrings Engine - Every Verb", () => {
    const { SizeArray, Strings, SubstringsEngine } = stringzilla;
    const needles = Strings.from(["he", "she"]);
    const engine = new SubstringsEngine(needles);
    const haystacks = Strings.from(["hershey", "sky", "she"]);
    assert.deepEqual([...engine.contains(haystacks)], [0b101]);
    assert.deepEqual(numbers(engine.counts(haystacks)), [3, 0, 2]);
    const { matches, offsets } = engine.search(haystacks);
    assert.deepEqual(numbers(offsets), [0, 3, 3, 5]);
    assert.deepEqual(
        numbers(matches),
        [0, 0, 0, 2, 0, 1, 3, 3, 0, 0, 4, 2, 2, 1, 0, 3, 2, 0, 1, 2],
    );

    const leftmost = new SubstringsEngine(needles, {
        overlapPolicy: "leftmost-longest",
        caseSensitivity: "uncased",
    });
    const { bytes, offsets: ends } = leftmost.replace(
        Strings.from(["HERshey", "sky"]),
        Strings.from(["-", "<>"]),
    );
    assert.deepEqual([...new Strings(bytes, ends)].map(decode), [
        "-R<>y",
        "sky",
    ]);
    assert.throws(
        () => leftmost.replace(haystacks, Strings.from(["-"])),
        RangeError,
    );
    assert.throws(() => engine.replace(haystacks, needles)); // Overlapping matches have no one rewrite

    const scores = engine.bm25Scores(haystacks, Float32Array.of(1, 1), {
        averageDocumentLength: 5,
    });
    assert.ok(scores[0] > 0 && scores[1] === 0 && scores[2] > 0);
    assert.throws(
        () => engine.bm25Scores(haystacks, Float32Array.of(1)),
        RangeError,
    );
    assert.throws(() => new SubstringsEngine(Strings.from([""])));

    // Matches past a short array are counted, not written
    const short = { matches: new SizeArray(4), offsets: new SizeArray(4) };
    assert.equal(engine.search(haystacks, { out: short }).matches, short.matches);
    assert.deepEqual(numbers(short.matches), [0, 0, 0, 2]);
    assert.deepEqual(numbers(short.offsets), [0, 3, 3, 5]);
});

test("Regex Engine - Every Verb", () => {
    const { RegexEngine, Strings } = stringzilla;
    const engine = new RegexEngine(
        Strings.from(["[0-9]+", "([a-z]+)@([a-z]+)"]),
    );
    const haystacks = Strings.from(["a 12 b 345", "bob@host", "-"]);
    assert.deepEqual([...engine.contains(haystacks)], [0b011]);
    assert.deepEqual(numbers(engine.counts(haystacks)), [2, 1, 0]);
    const { matches, offsets } = engine.search(haystacks);
    assert.deepEqual(numbers(offsets), [0, 2, 3, 3]);
    assert.deepEqual(numbers(matches), [0, 0, 2, 2, 0, 0, 7, 3, 1, 1, 0, 8]);
    const rewritten = engine.replace(
        haystacks,
        Strings.from(["<$0>", "$2/$1"]),
    );
    assert.deepEqual(
        [...new Strings(rewritten.bytes, rewritten.offsets)].map(decode),
        ["a <12> b <345>", "host/bob", "-"],
    );
    const extracted = engine.extract(haystacks, 1);
    assert.deepEqual(numbers(extracted.offsets), [0, 0, 3, 3]);
    assert.deepEqual(
        numbers(extracted.groups),
        [1, 0, 0, 8, 1, 1, 0, 3, 1, 2, 4, 4],
    );
    assert.throws(() => engine.extract(haystacks, 2), RangeError);

    const uncased = new RegexEngine(Strings.from(["straße"]), {
        caseSensitivity: "uncased",
    });
    assert.deepEqual(
        numbers(uncased.counts(Strings.from(["STRASSE Straße"]))),
        [2],
    );
    assert.throws(
        () => new RegexEngine(Strings.from(["fine", "(open"])),
        /Pattern 1 breaks/,
    );
});

test("Subdocuments Engine - Every Verb", () => {
    const { Strings, SubdocumentsEngine } = stringzilla;
    const engine = new SubdocumentsEngine(
        Strings.from(["$.a[?@ > 1]", "$..name"]),
    );
    const documents = Strings.from([
        '{"a": [1, 2, 3]}',
        "{}",
        '{"b": {"name": "c"}}',
    ]);
    assert.deepEqual([...engine.contains(documents)], [0b101]);
    assert.deepEqual(numbers(engine.counts(documents)), [2, 0, 1]);
    const { matches, offsets } = engine.search(documents);
    assert.deepEqual(numbers(offsets), [0, 2, 2, 3]);
    assert.deepEqual(numbers(matches), [0, 0, 10, 1, 0, 0, 13, 1, 2, 1, 15, 3]);

    const xml = new SubdocumentsEngine(Strings.from(["/a/b/text()"]), {
        format: "xml",
    });
    assert.deepEqual(
        numbers(xml.counts(Strings.from(["<a><b>x</b><b>y</b></a>"]))),
        [2],
    );
    assert.throws(
        () => new SubdocumentsEngine(Strings.from(["$.a", "$["])),
        /Path 1 breaks/,
    );
    const malformed = Strings.from(["{}", "{", "{"]);
    for (const verb of ["counts", "search"])
        assert.throws(() => engine[verb](malformed), /Text 1 breaks/);
    assert.throws(() => engine.counts(malformed), SyntaxError);
});

test("Engines - Empty Batches, Reused Outputs and Short Ones", () => {
    const { Strings } = stringzilla;
    const texts = Strings.from(batch.slice(0, 20));
    for (const [name, verb] of Object.entries(batchVerbs())) {
        const outputs = outputsOf(verb(Strings.from([])));
        for (const [key, output] of Object.entries(outputs))
            assert.deepEqual(
                [name, key, numbers(output)],
                [name, key, key === "offsets" ? [0] : []],
            );

        const expected = outputsOf(verb(texts));
        const reused = Object.fromEntries(
            Object.entries(expected).map(([key, { length, constructor }]) => [
                key,
                new constructor(length + 1).fill(
                    constructor === BigUint64Array ? 7n : 7,
                ),
            ]),
        );
        const result = outputsOf(verb(texts, { out: reused.out ?? reused }));
        for (const [key, output] of Object.entries(expected)) {
            assert.equal(result[key], reused[key]);
            assert.deepEqual(
                [name, key, numbers(result[key])],
                [name, key, [...numbers(output), 7]],
            );
        }

        const short = Object.fromEntries(
            Object.entries(expected).map(([key, { length, constructor }]) => [
                key,
                new constructor(length - 1),
            ]),
        );
        assert.throws(
            () => verb(texts, { out: short.out ?? short }),
            RangeError,
        );
    }
});

test("Engines - Offsets That Step Back", () => {
    const { Strings } = stringzilla;
    const bad = new Strings(encode("hello world"), Int32Array.of(0, 9, 5, 11));
    const engine = new stringzilla.SubstringsEngine(Strings.from(["o"]));
    assert.throws(() => engine.counts(bad), RangeError);
    assert.throws(() => new stringzilla.LevenshteinEngine(bad), RangeError);
});

test("Stream - The Same Outputs at Any Count of Threads", () => {
    const { Stream, Strings } = stringzilla;
    const texts = Strings.from(batch);
    for (const [name, verb] of Object.entries(batchVerbs())) {
        const expected = outputsOf(verb(texts));
        for (const count of [1, 8, 0]) {
            const outputs = outputsOf(
                verb(texts, { stream: Stream.cpu(count) }),
            );
            for (const [key, output] of Object.entries(expected))
                assert.ok(
                    stringzilla.equal(
                        viewBytes(outputs[key]),
                        viewBytes(output),
                    ),
                    `${name} at ${count}`,
                );
        }
    }
    assert.equal(Stream.cpu(1).threads, 1);
    assert.ok(Stream.cpu().threads >= 1);
    for (const count of [-1, 1.5, NaN, "8"])
        assert.throws(() => Stream.cpu(count), RangeError);
    const engine = new stringzilla.RegexEngine(Strings.from(["a"]));
    assert.throws(
        () => engine.counts(texts, { stream: { threads: 8 } }),
        TypeError,
    );
});

function viewBytes({ buffer, byteOffset, byteLength }) {
    return new Uint8Array(buffer, byteOffset, byteLength);
}

test("Capabilities - Enabled Is Detected and Compiled, With Serial", () => {
    const { Capability, Device } = stringzilla;
    const { cpu } = Device;
    assert.equal(
        cpu.capabilitiesEnabled,
        cpu.capabilitiesDetected & cpu.capabilitiesCompiled,
    );
    assert.equal(
        cpu.capabilitiesEnabled & Capability.serial,
        Capability.serial,
    );
    if (/^wasm\d/.test(runtime)) {
        const [, capability] = runtime.split("-");
        assert.equal(
            cpu.capabilitiesEnabled & Capability[capability],
            Capability[capability],
        );
    }
});

test("Capabilities - Names, Groups, and Devices", () => {
    const { Capability, Device } = stringzilla;
    assert.ok(Object.isFrozen(Capability));
    assert.equal(Capability.serial, 1n);
    assert.equal(Capability.cuda, 1n << 48n);
    assert.equal(Capability.cpus & Capability.gpus, 0n);
    assert.equal(Capability.gpus & Capability.metal, Capability.metal);
    assert.equal(Capability.any, (1n << 64n) - 1n);

    // One CPU, refusing the ordinal past it, and GPUs counted by their runtimes where any exist
    assert.equal(Device.countDevices("cpu"), 1);
    assert.throws(() => new Device("cpu", 1), RangeError);
    assert.throws(() => Device.countDevices("tpu"), TypeError);
    for (const kind of ["cuda", "rocm", "metal"]) {
        const count = Device.countDevices(kind);
        assert.throws(() => new Device(kind, count), RangeError);
        if (count)
            assert.equal(
                new Device(kind, 0).capabilitiesCompiled & Capability.cpus,
                0n,
            );
    }
});
