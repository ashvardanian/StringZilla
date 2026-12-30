"""The Mojo binding's tests, registered in `main` since Mojo has no test discovery.

Every one calls the library, and is skipped when it is not on the loader path. Expectations come from
plain loops over the same bytes, or from published vectors.

File: mojo/test.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.sys.info import size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from stringzilla import (
    Allocator,
    AES256CTRKey,
    AES256GCMDecryptor,
    AES256GCMEncryptor,
    AES256GCMKey,
    AES256Nonce,
    AES256Secret,
    Byteset,
    Capability,
    CaseSensitivity,
    CPUStream,
    CUDAStream,
    CUDAUnifiedAllocator,
    EscapeKind,
    Hasher,
    HeapAllocator,
    LevenshteinEngine,
    LevenshteinSymbol,
    Library,
    Match,
    NgramsEngine,
    NormalForm,
    Ordering,
    RegexEngine,
    SUBSTRINGS_HOT_STATES_AUTO,
    SHA256,
    SHA256Digest,
    SortDirection,
    SplitKind,
    Status,
    Stream,
    StringView,
    Strings,
    StringsSpan,
    StringsView,
    SubdocumentsEngine,
    SubdocumentsFormat,
    SubdocumentsOptions,
    SubstringsBM25,
    SubstringsEngine,
    SubstringsOverlapPolicy,
    UTF8UncasedMatch,
    UTF8UncasedNeedle,
    Vector,
    Workspace,
    bytesum,
    equal,
    fill_random,
    find,
    find_byte,
    find_byteset,
    find_strings,
    hash,
    hash_multiseed,
    hash_strings,
    intersect,
    order,
    rfind,
    rfind_byte,
    rfind_byteset,
    sha256_multistate_digest,
    sha256_multistate_update,
    sort_order,
    sort_uncased_order,
    split_byteset,
    strings_escape,
    strings_escape_workspace,
    strings_join,
    strings_lookup,
    strings_lookup_workspace,
    strings_normalize,
    strings_normalize_workspace,
    strings_split,
    strings_split_lines,
    strings_to_rows,
    strings_to_tape,
    strings_to_tape_workspace,
    strings_unescape,
    strings_unescape_workspace,
    utf8_count,
    utf8_count_strings,
    utf8_decode,
    utf8_delimiters,
    utf8_find_cased,
    utf8_find_denormalized,
    utf8_graphemes,
    utf8_linebreaks,
    utf8_newlines,
    utf8_normalize,
    utf8_seek,
    utf8_sentences,
    utf8_uncased_fold,
    utf8_uncased_order,
    utf8_uncased_search,
    utf8_whitespaces,
    utf8_wordbreaks,
)


# region Shared Testing
def _skipped(reason: String):
    """Announces a skipped test, so a run shows what it left out rather than passing in silence."""
    print("skipped:", reason)


def _split_mix_bits(value: UInt64) -> UInt64:
    """SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits."""
    var mixed = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EB
    return mixed ^ (mixed >> 31)


def _stream_key(seed: UInt64, name: String, index: UInt64 = 0) -> UInt64:
    """The `index`-th stream of the family `name` under `seed`, identical in C, C++, Rust and Python."""
    var hashed: UInt64 = 0xCBF29CE484222325
    for byte in name.as_bytes():
        hashed = (hashed ^ UInt64(byte)) * 0x100000001B3
    return _split_mix_bits(_split_mix_bits(seed ^ hashed) + index)


# endregion Shared Testing


comptime library_missing_k = "the shared library is not on the loader path"


def _library_is_present() -> Bool:
    try:
        _ = Library()
        return True
    except error:
        return error.status != Status.LIBRARY_MISSING


def _letters(name: String, index: UInt64, count: Int, alphabet: String) -> List[UInt8]:
    """`count` bytes of `alphabet`, drawn from the `index`-th stream of the family `name`."""
    var letters = List[UInt8]()
    var key = _stream_key(42, name, index)
    for position in range(count):
        letters.append(
            alphabet.as_bytes()[Int(_split_mix_bits(key + UInt64(position)) % UInt64(alphabet.byte_length()))]
        )
    return letters^


def _matches_at(haystack: Span[UInt8, _], needle: Span[UInt8, _], offset: Int) -> Bool:
    for position in range(len(needle)):
        if haystack[offset + position] != needle[position]:
            return False
    return True


def _from_hex(digits: String) -> List[UInt8]:
    var bytes = List[UInt8]()
    var nibbles = digits.as_bytes()
    for position in range(0, len(nibbles), 2):
        var byte = UInt8(0)
        for nibble in nibbles[position : position + 2]:
            byte = byte * 16 + (nibble - 48 if nibble < 58 else nibble - 87)
        bytes.append(byte)
    return bytes^


def _array[count: Int](bytes: Span[UInt8, _]) -> Array[UInt8, count]:
    var array = Array[UInt8, count](fill=0)
    for position in range(count):
        array[position] = bytes[position]
    return array^


def _workspace(shape: Workspace) raises -> Vector[DType.uint8, HeapAllocator]:
    return Vector[DType.uint8, HeapAllocator](HeapAllocator(), shape.device.fastest_bytes)


def _text(bytes: Span[UInt8, _]) -> String:
    return String(unsafe_from_utf8=bytes)


def _edit_distance(first: Span[UInt8, _], second: Span[UInt8, _]) -> Int:
    var row = List[Int](length=len(second) + 1, fill=0)
    for column in range(len(second) + 1):
        row[column] = column
    for index in range(len(first)):
        var diagonal = row[0]
        row[0] = index + 1
        for column in range(len(second)):
            var above = row[column + 1]
            row[column + 1] = min(diagonal + Int(first[index] != second[column]), min(above, row[column]) + 1)
            diagonal = above
    return row[len(second)]


def test_enabled_cpu_capabilities_name_the_baseline() raises:
    """Every stream may fall back to serial kernels."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    assert_true(cpu.capabilities().contains(Capability.SERIAL))
    assert_equal(cpu.library().capabilities_name(Capability.SERIAL), "serial")
    assert_true(cpu.library().count_devices[Capability.CUDA]() >= 0)
    cpu.synchronize()


def test_finds_agree_with_a_plain_loop() raises:
    """Every search lands where a byte-by-byte scan does, from both ends."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    for index in range(64):
        var haystack = _letters("finds", UInt64(index), index * 3, "abc")
        var needle = _letters("needles", UInt64(index), 1 + index % 4, "abc")
        var first: Optional[Int] = None
        var last: Optional[Int] = None
        for offset in range(len(haystack) - len(needle) + 1):
            if _matches_at(haystack, needle, offset):
                if not first:
                    first = offset
                last = offset
        assert_true(find(haystack, needle, cpu) == first)
        assert_true(rfind(haystack, needle, cpu) == last)

        first = None
        last = None
        for offset in range(len(haystack)):
            if haystack[offset] == needle[0]:
                if not first:
                    first = offset
                last = offset
        assert_true(find_byte(haystack, needle[0], cpu) == first)
        assert_true(rfind_byte(haystack, needle[0], cpu) == last)
        assert_true(find_byteset(haystack, Byteset(needle[:1]), cpu) == first)
        assert_true(rfind_byteset(haystack, Byteset(needle[:1]), cpu) == last)
        assert_false(Bool(find_byteset(haystack, Byteset("abc").inverted(), cpu)))


def test_empty_needle_matches_both_ends() raises:
    """An empty needle matches at the start, and from the end at the end."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    assert_equal(find("abc", "", cpu).value(), 0)
    assert_equal(rfind("abc", "", cpu).value(), 3)
    assert_equal(find("", "", cpu).value(), 0)
    assert_equal(find("abc", "", cpu, skip=3).value(), 3)


def test_searches_start_and_end_where_asked() raises:
    """Offsets count from the whole haystack after a skip, a skip past the end finds nothing, and `until` is inclusive.
    """
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var letter = UInt8(ord("a"))
    assert_equal(find("abcabc", "abc", cpu, skip=1).value(), 3)
    assert_equal(find_byte("abcabc", letter, cpu, skip=1).value(), 3)
    assert_equal(find_byteset("abcabc", Byteset("a"), cpu, skip=1).value(), 3)
    assert_false(Bool(find("abc", "", cpu, skip=4)))
    assert_false(Bool(find_byte("abc", letter, cpu, skip=4)))
    assert_false(Bool(find_byteset("abc", Byteset("a"), cpu, skip=4)))
    assert_equal(rfind_byteset("abcabc", Byteset("a"), cpu, until=3).value(), 3)
    assert_equal(rfind_byteset("abcabc", Byteset("a"), cpu, until=2).value(), 0)
    assert_false(Bool(rfind_byteset("abcabc", Byteset("a"), cpu, until=-2)))


def test_splits_keep_empty_parts() raises:
    """Splits yield what a plain loop cuts, keep empty parts at both ends, and work under `enumerate`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    for index in range(32):
        var text = _letters("splits", UInt64(index), index * 5, "ab,;")
        var start = 0
        var parts = 0
        for part in split_byteset(text, Byteset(",;"), cpu):
            var end = start
            while end < len(text) and text[end] != UInt8(ord(",")) and text[end] != UInt8(ord(";")):
                end += 1
            assert_equal(_text(part), _text(Span(text)[start:end]))
            start = end + 1
            parts += 1
        assert_equal(start, len(text) + 1)
        assert_true(parts > 0)
    var expected: List[String] = ["", "a", "", ""]
    var count = 0
    for position, line in enumerate(split_byteset("\na\n\n", Byteset("\n"), cpu)):
        assert_equal(_text(line), expected[position])
        count += 1
    assert_equal(count, 4)


def test_equal_and_order_follow_bytes() raises:
    """Strings of other lengths differ, and a prefix comes before what extends it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    assert_true(equal("same", "same", cpu))
    assert_false(equal("same", "sane", cpu))
    assert_false(equal("same", "same longer", cpu))
    assert_true(order("apple", "banana", cpu) == Ordering.LESS)
    assert_true(order("apple", "app", cpu) == Ordering.GREATER)
    assert_true(order("apple", "apple", cpu) == Ordering.EQUAL)


def test_streamed_hash_matches_one_shot() raises:
    """Chunks, seeds and columns all reach the hash of the whole string."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var text = _letters("hashes", 0, 300, "abcdefgh")
    var sum = UInt64(0)
    for byte in text:
        sum += UInt64(byte)
    assert_equal(bytesum(text, cpu), sum)

    var seeds: List[UInt64] = [0, 1, 42]
    var several = List[UInt64](length=3, fill=0)
    hash_multiseed(text, seeds, several, cpu)
    for index in range(len(seeds)):
        var hasher = Hasher(seeds[index], cpu)
        for start in range(0, len(text), 77):
            hasher.update(Span(text)[start : min(start + 77, len(text))], cpu)
        assert_equal(hasher.digest(cpu), hash(text, seeds[index], cpu))
        assert_equal(several[index], hash(text, seeds[index], cpu))
    assert_true(several[0] != several[1])

    var words: List[String] = ["", "a", "a string too long to live inside its own header"]
    var column = List[UInt64](length=3, fill=0)
    hash_strings(StringsView.of(words), column, 7, cpu)
    for index in range(len(words)):
        assert_equal(column[index], hash(words[index], 7, cpu))
    var refused: Status
    refused = Status.SUCCESS
    try:
        hash_strings(StringsView.of(words), Span(column)[:2], 7, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short output must be refused")


def test_fill_random_repeats_for_one_nonce() raises:
    """One nonce always writes the same bytes, and another writes others."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var first = List[UInt8](length=100, fill=0)
    var second = List[UInt8](length=100, fill=1)
    fill_random(first, 7, cpu)
    fill_random(second, 7, cpu)
    assert_true(first == second)
    fill_random(second, 8, cpu)
    assert_false(first == second)


def test_sha256_matches_the_standard() raises:
    """Chunked and parallel digests reach the vectors of FIPS 180-4."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var abc = _array[32](_from_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"))
    var nothing = _array[32](_from_hex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"))
    var state = SHA256(cpu)
    state.update("a", cpu)
    state.update("bc", cpu)
    assert_true(Span(state.digest(cpu)) == Span(abc))

    var states: List[SHA256] = [SHA256(cpu), SHA256(cpu)]
    var texts: List[String] = ["abc", ""]
    sha256_multistate_update(states, StringsView.of(texts), cpu)
    var digests = List[SHA256Digest](length=2, fill=SHA256Digest(fill=0))
    sha256_multistate_digest(states, digests, cpu)
    assert_true(Span(digests[0]) == Span(abc))
    assert_true(Span(digests[1]) == Span(nothing))
    var refused: Status
    refused = Status.SUCCESS
    try:
        sha256_multistate_digest(states, Span(digests)[:1], cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a digest per state must be demanded")


def test_sort_order_orders_strings_lexicographically() raises:
    """Permutations sort stably, backwards, by a prefix, and ignoring case."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var words: List[String] = ["banana", "Apple", "cherry", "apple", "banana"]
    var strings = StringsView.of(words)
    var places = List[Int](length=5, fill=0)
    sort_order(strings, places, 0, SortDirection.ASCENDING, cpu)
    assert_equal(places, [1, 3, 0, 4, 2])
    sort_order(strings, places, 0, SortDirection.DESCENDING, cpu)
    assert_equal(places, [2, 0, 4, 3, 1])
    sort_order(strings, places, 2, SortDirection.ASCENDING, cpu)
    assert_equal(places[0], 1)
    assert_equal(places[1], 3)
    sort_uncased_order(strings, places, 0, SortDirection.ASCENDING, cpu)
    assert_equal(places, [1, 3, 0, 4, 2])
    var refused: Status
    refused = Status.SUCCESS
    try:
        sort_order(strings, Span(places)[:4], 0, SortDirection.ASCENDING, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short permutation must be refused")


def test_intersect_finds_the_shared_strings() raises:
    """Each shared string is paired once, wherever it is in either collection."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var first: List[String] = ["a", "b", "", "d"]
    var second: List[String] = ["d", "x", "a", "", "y"]
    var first_positions = List[Int](length=4, fill=0)
    var second_positions = List[Int](length=4, fill=0)
    var count = intersect(StringsView.of(first), StringsView.of(second), 42, first_positions, second_positions, cpu)
    assert_equal(count, 3)
    for index in range(count):
        assert_equal(first[first_positions[index]], second[second_positions[index]])
    var refused: Status
    refused = Status.SUCCESS
    try:
        _ = intersect(
            StringsView.of(first), StringsView.of(second), 0, Span(first_positions)[:3], second_positions, cpu
        )
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "outputs shorter than the smaller collection must be refused")


def test_utf8_runes_match_std_codepoints() raises:
    """Counting, seeking and decoding agree with the codepoints of the standard library."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var text = String("caf\u00e9 \u4e16\u754c \U0001f600!")
    var expected = List[UInt32]()
    for codepoint in text.codepoints():
        expected.append(codepoint.to_u32())
    assert_equal(utf8_count(text, cpu), len(expected))

    var runes = List[UInt32](length=3, fill=0)
    var decoded = List[UInt32]()
    var start = 0
    while start < text.byte_length():
        var runes_count, bytes_consumed = utf8_decode(text.as_bytes()[start:], runes, cpu)
        for index in range(runes_count):
            decoded.append(runes[index])
        start += bytes_consumed
    assert_true(decoded == expected)
    assert_equal(utf8_seek(text, 4, cpu).value(), 5)
    assert_false(Bool(utf8_seek(text, 40, cpu)))


def test_column_rune_counts_name_the_first_malformed_string() raises:
    """Validation counts runes per string, and names the one that is not UTF-8."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var data: List[UInt8] = [97, 195, 169, 255]
    var offsets: List[UInt32] = [0, 1, 3, 4]
    var strings = StringsView.of(data, offsets)
    var runes = List[Int](length=3, fill=0)
    var malformed_index = -1
    utf8_count_strings(StringsView.of(data, Span(offsets)[:3]), runes, malformed_index, cpu)
    assert_equal(malformed_index, 2)
    assert_equal(runes[0] + runes[1], 2)
    var refused: Status
    refused = Status.SUCCESS
    try:
        utf8_count_strings(strings, runes, malformed_index, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_UTF8, "a lone 0xFF must be refused")
    assert_equal(malformed_index, 2)


def test_segments_split_alike_at_every_batch_size() raises:
    """Every segmenter tiles the text, and batches of two find the boundaries of one large batch."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var text = String("Hello, world! It's 3.14 e\u0301. Really? Yes.")
    var small = List[Int](length=2, fill=0)
    var large = List[Int](length=64, fill=0)
    var count: Int
    var start: Int
    var index: Int
    count = utf8_graphemes(text, large, cpu)
    start = 0
    index = 0
    while start < text.byte_length():
        for length in small[: utf8_graphemes(text.as_bytes()[start:], small, cpu)]:
            assert_equal(length, large[index])
            start += length
            index += 1
    assert_equal(index, count)
    assert_equal(count, utf8_count(text, cpu) - 1)
    count = utf8_wordbreaks(text, large, cpu)
    start = 0
    index = 0
    while start < text.byte_length():
        for length in small[: utf8_wordbreaks(text.as_bytes()[start:], small, cpu)]:
            assert_equal(length, large[index])
            start += length
            index += 1
    assert_equal(index, count)
    count = utf8_sentences(text, large, cpu)
    start = 0
    index = 0
    while start < text.byte_length():
        for length in small[: utf8_sentences(text.as_bytes()[start:], small, cpu)]:
            assert_equal(length, large[index])
            start += length
            index += 1
    assert_equal(index, count)
    assert_equal(count, 4)
    count = utf8_linebreaks(text, large, cpu)
    start = 0
    index = 0
    while start < text.byte_length():
        for length in small[: utf8_linebreaks(text.as_bytes()[start:], small, cpu)]:
            assert_equal(length, large[index])
            start += length
            index += 1
    assert_equal(index, count)


def test_utf8_tokens_break_at_unicode_separators() raises:
    """Newlines join CR LF, and white spaces and delimiters reach past ASCII."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var text = String("a\r\nb\u2028c, d")
    var offsets = List[Int](length=8, fill=0)
    var lengths = List[Int](length=8, fill=0)
    var count, consumed = utf8_newlines(text, offsets, lengths, cpu)
    assert_equal(count, 2)
    assert_equal(consumed, text.byte_length())
    assert_equal(offsets[:2], [1, 4])
    assert_equal(lengths[:2], [2, 3])
    count, _ = utf8_whitespaces(text, offsets, lengths, cpu)
    assert_equal(offsets[count - 1], find(text, " ", cpu).value())
    count, _ = utf8_delimiters(text, offsets, Span(lengths)[:8], cpu)
    assert_true(find(text, ",", cpu).value() in offsets[:count])
    var refused: Status
    refused = Status.SUCCESS
    try:
        _ = utf8_newlines(text, offsets, Span(lengths)[:4], cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "outputs of two lengths must be refused")


def test_utf8_normalize_matches_golden_vectors() raises:
    """Composition, decomposition and compatibility reach the published forms, and violations are located."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var composed = String("caf\u00e9")
    var decomposed = String("cafe\u0301")
    var target = List[UInt8](length=256, fill=0)
    var written = 0
    utf8_normalize(decomposed, NormalForm.NFC, target, written, cpu)
    assert_equal(_text(target[:written]), composed)
    utf8_normalize(composed, NormalForm.NFD, target, written, cpu)
    assert_equal(_text(target[:written]), decomposed)
    utf8_normalize("\ufb01", NormalForm.NFKC, target, written, cpu)
    assert_equal(_text(target[:written]), "fi")
    assert_false(Bool(utf8_find_denormalized(composed, NormalForm.NFC, cpu)))
    assert_true(utf8_find_denormalized(composed, NormalForm.NFD, cpu).value() == 3)
    var refused: Status
    refused = Status.SUCCESS
    try:
        utf8_normalize(composed, NormalForm.NFC, Span(target)[: 3 * 5 - 1], written, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a target below the worst case must be refused")


def test_utf8_uncased_search_matches_across_expansions() raises:
    """Folding lets a sharp s match two letters, and reports the bytes that matched."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var haystack = String("die STRASSE")
    var needle = String("stra\u00dfe")
    assert_true(utf8_uncased_search(haystack, UTF8UncasedNeedle(needle, cpu), cpu).value() == UTF8UncasedMatch(4, 7))
    assert_false(Bool(utf8_uncased_search(haystack, UTF8UncasedNeedle("weg", cpu), cpu)))
    assert_true(utf8_uncased_order(needle, "STRASSE", cpu) == Ordering.EQUAL)
    assert_true(utf8_uncased_order("a", "B", cpu) == Ordering.LESS)
    assert_equal(utf8_find_cased("12 x", cpu).value(), 3)
    assert_false(Bool(utf8_find_cased("12 !", cpu)))

    var target = List[UInt8](length=3 * needle.byte_length(), fill=0)
    var written = 0
    utf8_uncased_fold(needle, target, written, cpu)
    assert_equal(_text(target[:written]), "strasse")
    var refused: Status
    refused = Status.SUCCESS
    try:
        utf8_uncased_fold(needle, Span(target)[1:], written, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a target below the worst case must be refused")


def test_columns_escape_and_unescape() raises:
    """A tape one verb writes reads back through the next, over an owned tape."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var words: List[String] = ['say "hi"', "", "line\nbreak"]
    var strings = StringsView.of(words)
    var capacity = 0
    var shape = strings_escape_workspace(3, 18, EscapeKind.JSON, capacity, cpu)
    var scratch = _workspace(shape)
    var escaped = Strings[DType.uint32, HeapAllocator](HeapAllocator(), 3, capacity)
    strings_escape(strings, EscapeKind.JSON, escaped.span(), scratch.span(), cpu)
    assert_equal(_text(escaped.view()[0]), 'say \\"hi\\"')
    assert_equal(len(escaped.view()[1]), 0)

    _ = strings_unescape_workspace(3, capacity, capacity, cpu)
    var restored = Strings[DType.uint64, HeapAllocator](HeapAllocator(), 3, capacity)
    var malformed_index = -1
    strings_unescape(escaped.view(), EscapeKind.JSON, restored.span(), malformed_index, scratch.span(), cpu)
    assert_equal(malformed_index, 3)
    for index in range(3):
        assert_equal(_text(restored.view()[index]), words[index])

    var broken: List[String] = ["fine", "\\x"]
    var refused: Status
    refused = Status.SUCCESS
    try:
        strings_unescape(StringsView.of(broken), EscapeKind.JSON, restored.span(), malformed_index, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_UTF8, "an unknown escape must be refused")
    assert_equal(malformed_index, 1)


def test_a_short_tape_names_the_bytes_it_needs() raises:
    """Too small a payload is no error: the last offset says what to retry with."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var words: List[String] = ["one", "three"]
    var data = List[UInt8](length=4, fill=0)
    var offsets = List[UInt32](length=3, fill=0)
    var none = List[UInt8]()
    strings_to_tape(StringsView.of(words), StringsSpan.of(data, offsets), none, cpu)
    assert_equal(offsets[2], 8)
    assert_equal(_text(data[:3]), "one")
    data.resize(8, 0)
    strings_to_tape(StringsView.of(words), StringsSpan.of(data, offsets), none, cpu)
    assert_equal(_text(StringsView.of(data, offsets)[1]), "three")
    var refused: Status
    refused = Status.SUCCESS
    try:
        strings_to_tape(StringsView.of(words), StringsSpan.of(data, Span(offsets)[:2]), none, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a tape of fewer strings must be refused")
    refused = Status.SUCCESS
    try:
        _ = StringsView.of(Span(data)[:7], offsets)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "offsets past the bytes must be refused")


def test_columns_map_normalize_and_pad() raises:
    """Lookups, normal forms and padded rows match plain loops."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var words: List[String] = ["abc", "cafe\u0301"]
    var strings = StringsView.of(words)
    var table = Array[UInt8, 256](fill=0)
    for byte in range(256):
        table[byte] = UInt8(byte ^ 32) if 97 <= byte < 123 else UInt8(byte)
    var capacity = 0
    var scratch = _workspace(strings_lookup_workspace(2, 9, capacity, cpu))
    var mapped = Strings[DType.uint32, HeapAllocator](HeapAllocator(), 2, capacity)
    strings_lookup(strings, table, mapped.span(), scratch.span(), cpu)
    assert_equal(_text(mapped.view()[0]), "ABC")

    scratch = _workspace(strings_normalize_workspace(2, 9, NormalForm.NFC, capacity, cpu))
    var normal = Strings[DType.uint32, HeapAllocator](HeapAllocator(), 2, capacity)
    strings_normalize(strings, NormalForm.NFC, normal.span(), scratch.span(), cpu)
    assert_equal(_text(normal.view()[1]), "caf\u00e9")
    assert_equal(strings_to_tape_workspace(2, 9, capacity, cpu).device.smallest_bytes, 0)
    assert_equal(capacity, 9)

    var rows = List[UInt8](length=8, fill=9)
    var longest = 0
    strings_to_rows(strings, rows, 4, longest, cpu)
    assert_equal(longest, 6)
    assert_equal(rows, [97, 98, 99, 0, 99, 97, 102, 101])
    var refused: Status
    refused = Status.SUCCESS
    try:
        strings_to_rows(strings, Span(rows)[:7], 4, longest, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "fewer rows than strings must be refused")


def test_split_tapes_follow_python() raises:
    """Each delimiter, runs of them, and lines split like `bytes.split` and `str.splitlines`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var data = List[UInt8](length=32, fill=0)
    var offsets = List[UInt32](length=17, fill=0)
    var spaces = String(" a  b ")
    var count = 0
    strings_split(spaces, Byteset(" "), SplitKind.EACH, StringsSpan.of(data, offsets), count, cpu)
    assert_equal(count, 5)
    strings_split(spaces, Byteset(" "), SplitKind.RUNS, StringsSpan.of(data, offsets), count, cpu)
    assert_equal(count, 2)
    assert_equal(_text(StringsView.of(data, Span(offsets)[:3])[1]), "b")
    strings_split_lines("x\r\ny\u2028z\n", StringsSpan.of(data, offsets), count, cpu)
    assert_equal(count, 3)
    assert_equal(_text(StringsView.of(data, Span(offsets)[:4])[2]), "z")


def test_column_joins_frame_every_row() raises:
    """Rows are framed, separated and measured before they are written."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var names: List[String] = ["Ada", "Grace"]
    var years: List[String] = ["1815", "1906"]
    var frames: List[StringView[ImmStaticOrigin]] = ["", ",", ""]
    comptime both = origin_of(names, years)
    var columns: List[StringsView[both]] = [
        StringsView.of(names).unsafe_origin_cast[both](),
        StringsView.of(years).unsafe_origin_cast[both](),
    ]
    var none = List[UInt8]()
    var output = List[UInt8](length=strings_join(columns, frames, "\n", none, cpu), fill=0)
    assert_equal(strings_join(columns, frames, "\n", output, cpu), len(output))
    assert_equal(_text(output), "Ada,1815\nGrace,1906")
    output.resize(strings_join(StringsView.of(names), "; ", none, cpu), 0)
    assert_equal(strings_join(StringsView.of(names), "; ", output, cpu), 10)
    assert_equal(_text(output), "Ada; Grace")
    var refused: Status
    refused = Status.SUCCESS
    try:
        _ = strings_join(columns, Span(frames)[:2], "", none, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a frame must follow every column")


def test_column_finds_agree_with_finds_in_each_string() raises:
    """A column search gives each string the offset of its own search."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var words: List[String] = ["pineapple", "", "apple", "pear"]
    var positions = List[Int](length=4, fill=0)
    find_strings(StringsView.of(words), "apple", positions, cpu)
    for index in range(len(words)):
        assert_equal(positions[index], find(words[index], "apple", cpu).or_else(-1))
    var refused: Status
    refused = Status.SUCCESS
    try:
        find_strings(StringsView.of(words), "apple", Span(positions)[:3], cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short output must be refused")


def test_aes256_counter_mode_seeks_to_any_offset() raises:
    """Counter mode undoes itself, and a tail decrypts alone."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var key = AES256CTRKey(AES256Secret(fill=17), cpu)
    var nonce = AES256Nonce(fill=34)
    var text = _letters("ciphers", 0, 100, "abcdefgh")
    var hidden = List[UInt8](length=100, fill=0)
    key.xor_into(nonce, 0, text, hidden, cpu)
    assert_false(hidden == text)
    var tail = List[UInt8](length=63, fill=0)
    key.xor_into(nonce, 37, Span(hidden)[37:], tail, cpu)
    assert_true(Span(tail) == Span(text)[37:])
    key.xor_in_place(nonce, 0, hidden, cpu)
    assert_true(hidden == text)
    var refused: Status
    refused = Status.SUCCESS
    try:
        key.xor_into(nonce, 0, text, tail, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "an output of another length must be refused")


def test_aes256_gcm_reaches_the_known_answers() raises:
    """One shot and chunks reach a vector of the GCM specification, and a forged tag leaves zeros."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var key = AES256GCMKey(
        _array[32](_from_hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308")), cpu
    )
    var nonce = _array[12](_from_hex("cafebabefacedbaddecaf888"))
    var associated = _from_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2")
    var plain = _from_hex("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72")
    plain.extend(_from_hex("1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39"))
    var expected = _from_hex("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa")
    expected.extend(_from_hex("8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"))
    var expected_tag = _array[16](_from_hex("76fc6ece0f4e1768cddf8853bb2d551b"))

    var output = List[UInt8](length=len(plain), fill=0)
    var tag = key.encrypt_into(nonce, associated, plain, output, cpu)
    assert_true(output == expected)
    assert_true(Span(tag) == Span(expected_tag))
    key.decrypt_in_place(nonce, associated, output, tag, cpu)
    assert_true(output == plain)
    tag = key.encrypt_in_place(nonce, associated, output, cpu)
    assert_true(output == expected)

    var encryptor = AES256GCMEncryptor(key, nonce, cpu)
    encryptor.associate(Span(associated)[:7], cpu)
    encryptor.associate(Span(associated)[7:], cpu)
    encryptor.update_into(Span(plain)[:21], Span(output)[:21], cpu)
    for index in range(21, len(plain)):
        output[index] = plain[index]
    encryptor.update_in_place(Span(output)[21:], cpu)
    assert_true(output == expected)
    assert_true(Span(encryptor.digest(cpu)) == Span(expected_tag))

    var decryptor = AES256GCMDecryptor(key, nonce, cpu)
    decryptor.associate(associated, cpu)
    decryptor.update_unverified_in_place(Span(output)[:21], cpu)
    decryptor.update_unverified_into(Span(expected)[21:], Span(output)[21:], cpu)
    decryptor.verify(tag, cpu)
    assert_true(output == plain)

    tag[0] ^= 1
    var refused: Status
    refused = Status.SUCCESS
    try:
        decryptor.verify(tag, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.AUTHENTICATION_FAILED, "a forged tag must be refused by a decryptor")
    refused = Status.SUCCESS
    try:
        key.decrypt_into(nonce, associated, expected, output, tag, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.AUTHENTICATION_FAILED, "a forged tag must be refused")
    for byte in output:
        assert_equal(byte, 0)


def test_bound_clips_distances_past_it() raises:
    """Distances agree with the textbook recurrence, rows apart by a stride, and clip past the bound."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var queries = List[String]()
    var candidates = List[String]()
    for index in range(4):
        queries.append(_text(_letters("queries", UInt64(index), 3 + 5 * index, "abc")))
        candidates.append(_text(_letters("candidates", UInt64(index), 20 - 5 * index, "abc")))
    var engine = LevenshteinEngine(StringsView.of(queries), LevenshteinSymbol.BYTES, cpu)
    assert_equal(engine.queries_count(), 4)
    assert_true(engine.symbol() == LevenshteinSymbol.BYTES)
    var scratch = _workspace(engine.distances_workspace(4, 50, cpu))
    var none = List[Int]()
    var visits: List[Int] = [3, 2, 1, 0]
    var exact = List[Int](length=20, fill=-1)
    engine.distances(StringsView.of(candidates), none, none, Int.max, exact, 5 * size_of[Int](), scratch.span(), cpu)
    var clipped = List[Int](length=16, fill=-1)
    engine.distances(StringsView.of(candidates), none, visits, 3, clipped, 4 * size_of[Int](), scratch.span(), cpu)
    for row in range(4):
        for column in range(4):
            var expected = _edit_distance(queries[row].as_bytes(), candidates[column].as_bytes())
            assert_equal(exact[row * 5 + column], expected)
            assert_equal(clipped[row * 4 + column], min(expected, 4))
        assert_equal(exact[row * 5 + 4], -1)
    var refused: Status
    refused = Status.SUCCESS
    try:
        engine.distances(StringsView.of(candidates), none, none, 3, Span(clipped)[:15], 32, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short block must be refused")
    visits[0] = 4
    refused = Status.SUCCESS
    try:
        engine.distances(StringsView.of(candidates), none, visits, 3, clipped, 32, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "an order past the candidates must be refused")
    candidates.clear()
    engine.distances(StringsView.of(candidates), none, none, 3, Span(clipped)[:0], 32, scratch.span(), cpu)


def test_radius_zeroes_pairs_past_it() raises:
    """Shares per width follow the N-grams each candidate holds, and texts alike sketch alike."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var queries: List[String] = ["abcdefgh"]
    var candidates: List[String] = ["abcdefgh", "abcdefgx", "abcdxxxx"]
    var widths: List[Int] = [3, 4]
    var engine = NgramsEngine(StringsView.of(queries), widths, 0, cpu)
    assert_equal(engine.queries_count(), 1)
    assert_equal(engine.widths_count(), 2)
    var scratch = _workspace(engine.overlaps_workspace(3, 24, cpu))
    var shares = List[Float32](length=6, fill=-1)
    engine.overlaps(StringsView.of(candidates), 1, shares, 24, 8, scratch.span(), cpu)
    assert_equal(shares, [1, 1, Float32(5) / 6, Float32(4) / 5, Float32(2) / 6, Float32(1) / 5])
    engine.overlaps(StringsView.of(candidates), 0, shares, 24, 8, scratch.span(), cpu)
    assert_equal(shares, [1, 1, 0, 0, 0, 0])
    var refused: Status
    refused = Status.SUCCESS
    try:
        engine.overlaps(StringsView.of(candidates), 1, Span(shares)[:5], 24, 8, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short block must be refused")

    candidates.clear()
    engine.overlaps(StringsView.of(candidates), 1, Span(shares)[:0], 24, 8, scratch.span(), cpu)

    var twins: List[String] = ["some shared text", "some shared text"]
    var sketching = _workspace(engine.sketches_workspace(2, 32, 64, cpu))
    var sketches = List[UInt8](length=128, fill=0)
    engine.sketches(StringsView.of(twins), 64, sketches, 64, sketching.span(), cpu)
    assert_true(Span(sketches)[:64] == Span(sketches)[64:])
    refused = Status.SUCCESS
    try:
        engine.sketches(StringsView.of(twins), 64, Span(sketches)[:127], 64, sketching.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short output must be refused")


def test_substrings_count_search_replace_and_score() raises:
    """Matches land where a plain scan finds them, and covers are rewritten."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var needles: List[String] = ["cat", "catalog"]
    var haystacks: List[String] = ["a catalog of cats", "nothing here"]
    var strings = StringsView.of(haystacks)
    var engine = SubstringsEngine(
        StringsView.of(needles),
        CaseSensitivity.CASED,
        SubstringsOverlapPolicy.OVERLAPPING,
        SUBSTRINGS_HOT_STATES_AUTO,
        0,
        0,
        cpu,
    )
    assert_equal(engine.needles_count(), 2)
    assert_true(engine.overlap_policy() == SubstringsOverlapPolicy.OVERLAPPING)
    var scratch = _workspace(engine.workspace(2, 29, cpu))
    var overflow = -1
    var contained: List[UInt8] = [0]
    engine.contains(strings, contained, scratch.span(), cpu)
    assert_equal(contained[0], 1)
    var counts = List[Int](length=3, fill=-1)
    engine.counts(strings, counts, 2 * size_of[Int](), overflow, scratch.span(), cpu)
    assert_equal(counts, [3, -1, 0])
    assert_equal(overflow, 0)

    var none = List[Match]()
    var offsets = List[Int](length=3, fill=-1)
    engine.search(strings, none, offsets, overflow, scratch.span(), cpu)
    assert_equal(offsets, [0, 3, 3])
    var matches = List[Match](length=3, fill=Match(0, 0, 0, 0))
    engine.search(strings, matches, offsets, overflow, scratch.span(), cpu)
    for found in matches:
        assert_equal(found.byte_length, needles[found.needle_index].byte_length())
        assert_true(
            _matches_at(strings[found.haystack_index], needles[found.needle_index].as_bytes(), found.byte_offset)
        )

    var weights: List[Float32] = [1, 1]
    var lengths = List[Float32]()
    var scores = List[Float32](length=2, fill=-1)
    engine.bm25_scores(strings, lengths, SubstringsBM25(1.2, 0.75, 14.5), weights, scores, 4, scratch.span(), cpu)
    assert_true(scores[0] > 0 and scores[1] == 0)

    var replacements: List[String] = ["dog", "book"]
    var target = List[UInt8](length=32, fill=0)
    var refused: Status
    refused = Status.SUCCESS
    try:
        engine.replace(strings, StringsView.of(replacements), target, offsets, overflow, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNKNOWN, "overlapping matches must not be rewritten")
    refused = Status.SUCCESS
    try:
        engine.counts(strings, Span(counts)[:2], 16, overflow, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.UNEXPECTED_DIMENSIONS, "a short column must be refused")

    var cover = SubstringsEngine(
        StringsView.of(needles),
        CaseSensitivity.UNCASED,
        SubstringsOverlapPolicy.LEFTMOST_LONGEST,
        SUBSTRINGS_HOT_STATES_AUTO,
        0,
        0,
        cpu,
    )
    var cover_scratch = _workspace(cover.workspace(2, 29, cpu))
    cover.replace(strings, StringsView.of(replacements), target, offsets, overflow, cover_scratch.span(), cpu)
    assert_equal(_text(target[: offsets[1]]), "a book of dogs")


def test_regex_count_search_replace_and_extract() raises:
    """Patterns match leftmost-first, name their groups, and a malformed one is named."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var patterns: List[String] = ["([a-z]+)=([0-9]+)", "[A-Z]+"]
    var haystacks: List[String] = ["width=42 OK", "none"]
    var strings = StringsView.of(haystacks)
    var malformed_index = -1
    var engine = RegexEngine(StringsView.of(patterns), CaseSensitivity.CASED, 0, malformed_index, cpu)
    assert_equal(engine.patterns_count(), 2)
    var scratch = _workspace(engine.workspace(2, 15, cpu))
    var overflow = -1
    var contained: List[UInt8] = [0]
    engine.contains(strings, contained, overflow, scratch.span(), cpu)
    assert_equal(contained[0], 1)
    var counts = List[Int](length=2, fill=-1)
    engine.counts(strings, counts, size_of[Int](), overflow, scratch.span(), cpu)
    assert_equal(counts, [2, 0])
    var matches = List[Match](length=2, fill=Match(0, 0, 0, 0))
    var offsets = List[Int](length=3, fill=-1)
    engine.search(strings, matches, offsets, overflow, scratch.span(), cpu)
    assert_equal(offsets, [0, 2, 2])
    assert_true(matches[0] == Match(0, 0, 0, 8) and matches[1] == Match(0, 1, 9, 2))
    var groups = List[Match](length=3, fill=Match(0, 0, 0, 0))
    engine.extract(strings, 0, groups, offsets, overflow, scratch.span(), cpu)
    assert_equal(offsets, [0, 3, 3])
    assert_equal(groups[2].byte_offset, 6)
    var replacements: List[String] = ["$2", "ok"]
    var target = List[UInt8](length=16, fill=0)
    engine.replace(strings, StringsView.of(replacements), target, offsets, overflow, scratch.span(), cpu)
    assert_equal(_text(target[: offsets[2]]), "42 oknone")

    var broken: List[String] = ["fine", "(open"]
    var refused: Status
    refused = Status.SUCCESS
    try:
        _ = RegexEngine(StringsView.of(broken), CaseSensitivity.CASED, 0, malformed_index, cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_SYNTAX, "an unclosed group must be refused")
    assert_equal(malformed_index, 1)


def test_subdocuments_select_paths_of_json_and_xml() raises:
    """Paths select their nodes, and malformed documents and paths are named."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var cpu = CPUStream(Library())

    var paths: List[String] = ["$.name", "$.tags[*]"]
    var documents: List[String] = ['{"name":"Ada","tags":[1,2]}', "[]"]
    var strings = StringsView.of(documents)
    var malformed_index = -1
    var engine = SubdocumentsEngine(
        StringsView.of(paths), SubdocumentsFormat.JSON, SubdocumentsOptions.NONE, malformed_index, cpu
    )
    assert_equal(engine.paths_count(), 2)
    assert_true(engine.format() == SubdocumentsFormat.JSON)
    var scratch = _workspace(engine.workspace(2, 64, cpu))
    var overflow = -1
    var contained: List[UInt8] = [0]
    engine.contains(strings, contained, malformed_index, overflow, scratch.span(), cpu)
    assert_equal(contained[0], 1)
    assert_equal(malformed_index, 2)
    var counts = List[Int](length=2, fill=-1)
    engine.counts(strings, counts, size_of[Int](), malformed_index, overflow, scratch.span(), cpu)
    assert_equal(counts, [3, 0])
    var matches = List[Match](length=3, fill=Match(0, 0, 0, 0))
    var offsets = List[Int](length=3, fill=-1)
    engine.search(strings, matches, offsets, malformed_index, overflow, scratch.span(), cpu)
    assert_equal(offsets, [0, 3, 3])
    var name = matches[0]
    assert_equal(_text(strings[0][name.byte_offset : name.byte_offset + name.byte_length]), '"Ada"')

    documents[1] = "[1,"
    var refused: Status
    refused = Status.SUCCESS
    try:
        engine.counts(StringsView.of(documents), counts, 8, malformed_index, overflow, scratch.span(), cpu)
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_SYNTAX, "an unclosed array must be refused")
    assert_equal(malformed_index, 1)
    paths[1] = "$["
    refused = Status.SUCCESS
    try:
        _ = SubdocumentsEngine(
            StringsView.of(paths), SubdocumentsFormat.JSON, SubdocumentsOptions.NONE, malformed_index, cpu
        )
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_SYNTAX, "an unclosed path must be refused")
    assert_equal(malformed_index, 1)

    var queries: List[String] = ["//b"]
    var xml = SubdocumentsEngine(
        StringsView.of(queries), SubdocumentsFormat.XML, SubdocumentsOptions.NONE, malformed_index, cpu
    )
    var pages: List[String] = ["<a><b/><b/></a>"]
    var xml_scratch = _workspace(xml.workspace(1, 15, cpu))
    xml.counts(StringsView.of(pages), counts, 8, malformed_index, overflow, xml_scratch.span(), cpu)
    assert_equal(counts[0], 2)


def _device_strings[
    A: Allocator & ImplicitlyCopyable
](strings: List[String], allocator: A, cpu: CPUStream) raises -> Strings[DType.uint32, A]:
    var bytes = 0
    for string in strings:
        bytes += string.byte_length()
    var tape = Strings[DType.uint32](allocator, len(strings), bytes)
    var none = List[UInt8]()
    strings_to_tape(StringsView.of(strings), tape.span(), none, cpu)
    return tape^


def _engine_answers[
    A: Allocator & ImplicitlyCopyable
](allocator: A, stream: Stream[A.vendor], cpu: CPUStream) raises -> List[Int]:
    """What every engine answers about the same strings, all in the memory of one allocator."""
    comptime count = 100
    var texts = List[String]()
    var documents = List[String]()
    var bytes = 0
    for index in range(count):
        texts.append(_text(_letters("engines", UInt64(index), 1 + index, "abc")))
        documents.append(String('{"name":"', texts[index], '","tags":[1,', index, "]}"))
        bytes += documents[index].byte_length()
    var haystacks = _device_strings(texts, allocator, cpu)
    var pages = _device_strings(documents, allocator, cpu)

    var counts = Vector[DType.int](allocator, count)
    var offsets = Vector[DType.int](allocator, count + 1)
    var matches = Vector[DType.int](allocator, 4 * 100 * count)
    var malformed_index = Vector[DType.int](allocator, 1)
    var overflow = Vector[DType.int](allocator, 1)
    var room = Span[Match, origin_of(matches)](
        unsafe_ptr=matches.span().unsafe_ptr().unsafe_bitcast[Match](), length=100 * count
    )
    var answers = List[Int]()

    var needles: List[String] = ["ab", "abc", "ca"]
    var substrings = SubstringsEngine(
        StringsView.of(needles),
        CaseSensitivity.CASED,
        SubstringsOverlapPolicy.OVERLAPPING,
        SUBSTRINGS_HOT_STATES_AUTO,
        0,
        0,
        stream,
    )
    var scratch = Vector[DType.uint8](allocator, substrings.workspace(count, bytes, stream).device.fastest_bytes)
    substrings.counts(haystacks.view(), counts.span(), 8, overflow.span()[0], scratch.span(), stream)
    substrings.search(haystacks.view(), room, offsets.span(), overflow.span()[0], scratch.span(), stream)
    stream.synchronize()
    answers.append(overflow.span()[0])
    answers.extend(counts.span())
    answers.extend(offsets.span())
    var found = List[Int]()  # Overlapping matches of one haystack come in any order
    for match_index in range(offsets.span()[count]):
        var hit = room[match_index]
        found.append(((hit.haystack_index * 1000 + hit.byte_offset) * 10 + hit.needle_index) * 10 + hit.byte_length)
    sort(found)
    answers.extend(found^)

    var patterns: List[String] = ["a+b", "c[ab]{2}"]
    var regex = RegexEngine(StringsView.of(patterns), CaseSensitivity.CASED, 0, malformed_index.span()[0], stream)
    scratch = Vector[DType.uint8](allocator, regex.workspace(count, bytes, stream).device.fastest_bytes)
    regex.counts(haystacks.view(), counts.span(), 8, overflow.span()[0], scratch.span(), stream)
    regex.search(haystacks.view(), room, offsets.span(), overflow.span()[0], scratch.span(), stream)
    stream.synchronize()
    answers.append(overflow.span()[0])
    answers.extend(counts.span())
    answers.extend(offsets.span())
    answers.extend(matches.span()[: 4 * offsets.span()[count]])

    var paths: List[String] = ["$.name", "$.tags[*]"]
    var subdocuments = SubdocumentsEngine(
        StringsView.of(paths), SubdocumentsFormat.JSON, SubdocumentsOptions.NONE, malformed_index.span()[0], stream
    )
    scratch = Vector[DType.uint8](allocator, subdocuments.workspace(count, bytes, stream).device.fastest_bytes)
    subdocuments.search(
        pages.view(),
        room,
        offsets.span(),
        malformed_index.span()[0],
        overflow.span()[0],
        scratch.span(),
        stream,
    )
    stream.synchronize()
    answers.append(malformed_index.span()[0])
    answers.append(overflow.span()[0])
    answers.extend(offsets.span())
    answers.extend(matches.span()[: 4 * offsets.span()[count]])

    var queries: List[String] = ["abcabcabc", "ccc", "abacabadabacaba"]
    var levenshtein = LevenshteinEngine(StringsView.of(queries), LevenshteinSymbol.BYTES, stream)
    scratch = Vector[DType.uint8](allocator, levenshtein.distances_workspace(count, bytes, stream).device.fastest_bytes)
    var distances = Vector[DType.int](allocator, 3 * count)
    var none = List[Int]()
    levenshtein.distances(haystacks.view(), none, none, Int.max, distances.span(), 8 * count, scratch.span(), stream)
    stream.synchronize()
    answers.extend(distances.span())

    var widths: List[Int] = [2, 3]
    var ngrams = NgramsEngine(StringsView.of(queries), widths, 0, stream)
    scratch = Vector[DType.uint8](allocator, ngrams.overlaps_workspace(count, bytes, stream).device.fastest_bytes)
    var shares = Vector[DType.float32](allocator, 3 * count * 2)
    ngrams.overlaps(haystacks.view(), 1, shares.span(), count * 8, 8, scratch.span(), stream)
    stream.synchronize()
    for share in shares.span():
        answers.append(Int(share * 1000 + 0.5))
    return answers^


def test_cuda_engines_answer_like_the_cpu() raises:
    """Every engine finds, counts and measures the same on a GPU, in memory both sides reach."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if not library.count_devices[Capability.CUDA]():
        _skipped("no CUDA device answers")
        return
    var cpu = CPUStream(library)
    var cuda = CUDAStream(library)
    var expected = _engine_answers(HeapAllocator(), cpu, cpu)
    assert_equal(expected[0], 0)
    assert_equal(_engine_answers(CUDAUnifiedAllocator(cuda), cuda, cpu), expected)
    var adopted = CUDAStream.adopt(library, 0, 0)  # The default stream every process has.
    assert_equal(_engine_answers(CUDAUnifiedAllocator(adopted), adopted, cpu), expected)


def main() raises:
    var suite = TestSuite()
    suite.test[test_enabled_cpu_capabilities_name_the_baseline]()
    suite.test[test_finds_agree_with_a_plain_loop]()
    suite.test[test_empty_needle_matches_both_ends]()
    suite.test[test_searches_start_and_end_where_asked]()
    suite.test[test_splits_keep_empty_parts]()
    suite.test[test_equal_and_order_follow_bytes]()
    suite.test[test_streamed_hash_matches_one_shot]()
    suite.test[test_fill_random_repeats_for_one_nonce]()
    suite.test[test_sha256_matches_the_standard]()
    suite.test[test_sort_order_orders_strings_lexicographically]()
    suite.test[test_intersect_finds_the_shared_strings]()
    suite.test[test_utf8_runes_match_std_codepoints]()
    suite.test[test_column_rune_counts_name_the_first_malformed_string]()
    suite.test[test_segments_split_alike_at_every_batch_size]()
    suite.test[test_utf8_tokens_break_at_unicode_separators]()
    suite.test[test_utf8_normalize_matches_golden_vectors]()
    suite.test[test_utf8_uncased_search_matches_across_expansions]()
    suite.test[test_columns_escape_and_unescape]()
    suite.test[test_a_short_tape_names_the_bytes_it_needs]()
    suite.test[test_columns_map_normalize_and_pad]()
    suite.test[test_split_tapes_follow_python]()
    suite.test[test_column_joins_frame_every_row]()
    suite.test[test_column_finds_agree_with_finds_in_each_string]()
    suite.test[test_aes256_counter_mode_seeks_to_any_offset]()
    suite.test[test_aes256_gcm_reaches_the_known_answers]()
    suite.test[test_bound_clips_distances_past_it]()
    suite.test[test_radius_zeroes_pairs_past_it]()
    suite.test[test_substrings_count_search_replace_and_score]()
    suite.test[test_regex_count_search_replace_and_extract]()
    suite.test[test_subdocuments_select_paths_of_json_and_xml]()
    suite.test[test_cuda_engines_answer_like_the_cpu]()
    suite^.run()
