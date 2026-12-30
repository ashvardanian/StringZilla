/**
 *  @brief Unit tests for the StringZilla Java bindings.
 *  @file java/src/test/java/com/stringzilla/StringZillaTest.java
 *  @author Ash Vardanian
 */
package com.stringzilla;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import org.apache.lucene.util.BytesRef;
import org.junit.jupiter.api.Test;

class StringZillaTest {

    private static byte[] b(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
    }

    /** Reference byte-level find for cross-checking. */
    private static long byteFind(byte[] hay, byte[] needle) {
        if (needle.length == 0) return 0;
        outer:
        for (int i = 0; i <= hay.length - needle.length; i++) {
            for (int j = 0; j < needle.length; j++) if (hay[i + j] != needle[j]) continue outer;
            return i;
        }
        return -1;
    }

    @Test
    void find_heap_matchesReference() {
        for (String[] c : new String[][] {
            {"the quick brown fox", "quick"}, {"the quick brown fox", "fox"},
            {"the quick brown fox", "the"}, {"the quick brown fox", "cat"},
            {"aaaaa", "aa"}, {"héllo wörld", "wör"}
        }) {
            byte[] h = b(c[0]), n = b(c[1]);
            assertEquals(byteFind(h, n), Sz.find(h, n), c[0] + " / " + c[1]);
        }
    }

    @Test
    void find_offHeap_isExactAndZeroCopy() {
        byte[] h = b("the quick brown fox"), n = b("brown");
        try (Arena a = Arena.ofConfined()) {
            MemorySegment hs = a.allocate(h.length);
            MemorySegment.copy(h, 0, hs, JAVA_BYTE, 0, h.length);
            MemorySegment ns = a.allocate(n.length);
            MemorySegment.copy(n, 0, ns, JAVA_BYTE, 0, n.length);
            assertEquals(byteFind(h, n), Sz.find(hs, ns));
        }
    }

    @Test
    void rfind_matchesReference() {
        byte[] h = b("the the the"), n = b("the");
        assertEquals(8, Sz.rfind(h, n));
        assertEquals(-1, Sz.rfind(h, b("zzz")));
    }

    @Test
    void equal_and_compare() {
        assertTrue(Sz.equal(b("abc"), b("abc")));
        assertFalse(Sz.equal(b("abc"), b("abd")));
        assertFalse(Sz.equal(b("abc"), b("abcd")));
        assertTrue(Sz.order(b("abc"), b("abd")) < 0);
        assertTrue(Sz.order(b("abd"), b("abc")) > 0);
        assertEquals(0, Sz.order(b("abc"), b("abc")));
        assertTrue(Sz.order(b("ab"), b("abc")) < 0);
    }

    @Test
    void hash_isDeterministicAndSeedSensitive() {
        byte[] d = b("the quick brown fox jumps over the lazy dog");
        assertEquals(Sz.hash(d), Sz.hash(d));
        assertEquals(Sz.hash(d, 42), Sz.hash(d, 42));
        assertNotEquals(Sz.hash(d, 0), Sz.hash(d, 42));
    }

    @Test
    void hasher_streaming_equalsOneShot() {
        byte[] d = b("the quick brown fox jumps over the lazy dog");
        try (Sz.Hasher h = new Sz.Hasher(7)) {
            h.update(java.util.Arrays.copyOfRange(d, 0, 10));
            h.update(java.util.Arrays.copyOfRange(d, 10, d.length));
            assertEquals(Sz.hash(d, 7), h.digest());
            assertEquals(h.digest(), h.digest());
        }
    }

    @Test
    void close_twiceDoesNothing() {
        for (AutoCloseable handle :
                new AutoCloseable[] {new Sz.Hasher(7), new Sz.UTF8UncasedNeedle(b("fox")), new Sz.SHA256()})
            assertDoesNotThrow(() -> {
                handle.close();
                handle.close();
            });
    }

    @Test
    void bytesum_matchesManual() {
        byte[] d = b("StringZilla ÿþ");
        long expected = 0;
        for (byte x : d) expected += (x & 0xFF);
        assertEquals(expected, Sz.bytesum(d));
    }

    @Test
    void byteset_addContainsAndSearch() {
        Sz.Byteset set = Sz.Byteset.of(b("aeiou"));
        assertTrue(set.contains((byte) 'e'));
        assertFalse(set.contains((byte) 'z'));
        byte[] h = b("rhythm xy z aei");
        assertEquals(12, Sz.findByteset(h, set)); // first vowel 'a'
        assertEquals(14, Sz.rfindByteset(h, set)); // last vowel 'i'
    }

    @Test
    void capabilities_enabledIsDetectedAndCompiledWithSerial() {
        Sz.Device cpu = Sz.Device.cpu();
        long enabled = cpu.capabilitiesEnabled();
        assertEquals("serial", Sz.capabilitiesName(1));
        assertEquals(1, enabled & 1);
        assertEquals(enabled, cpu.capabilitiesDetected() & cpu.capabilitiesCompiled());
    }

    @Test
    void devices_refuseMissingOrdinalsAndCPUOnlyCalls() {
        assertEquals(1, Sz.Device.countDevices(Sz.DeviceKind.CPU));
        assertThrows(Sz.StatusException.class, () -> new Sz.Device(Sz.DeviceKind.CPU, 1));
        Sz.Device cpu = Sz.Device.cpu();
        cpu.configureThread(cpu.capabilitiesEnabled());
        for (Sz.DeviceKind kind : Sz.DeviceKind.values()) {
            if (kind == Sz.DeviceKind.CPU) continue;
            long count = Sz.Device.countDevices(kind);
            assertThrows(Sz.StatusException.class, () -> new Sz.Device(kind, count));
            if (count == 0) continue;
            Sz.Device gpu = new Sz.Device(kind, 0);
            assertEquals(0, gpu.capabilitiesCompiled() & ((1L << 48) - 1));
            assertThrows(Sz.MissingKernelException.class, () -> gpu.configureThread(-1));
        }
    }

    /** Zero-copy adapter: hash a Lucene BytesRef's backing bytes with no copy (heap slice via critical). */
    @Test
    void luceneBytesRef_zeroCopyHashMatches() {
        byte[] data = b("lucene term value");
        BytesRef ref = new BytesRef(data);
        MemorySegment slice = MemorySegment.ofArray(ref.bytes).asSlice(ref.offset, ref.length);
        assertEquals(Sz.hash(data, 1), Sz.hash(slice, 1));
    }

    // region Codepoints

    @Test
    void utf8Count_matchesCodePointCount() {
        String s = "héllo, 世界 🦖";
        assertEquals(s.codePointCount(0, s.length()), Sz.utf8Count(b(s)));
        // Codepoint counts are scalar-value counts, independent of the Unicode version.
        assertEquals(4L, Sz.utf8Count(b("你好世界"))); // four CJK ideographs
        assertEquals(6L, Sz.utf8Count(b("Hello🌍"))); // 5 ASCII + one astral emoji
    }

    @Test
    void utf8DecodeAll_matchesCodePoints() {
        String s = "AÉ世🦖";
        assertArrayEquals(s.codePoints().toArray(), Sz.utf8DecodeAll(b(s)));
        byte[] truncated = {'a', (byte) 0xE2, (byte) 0x82}; // "€" missing its last byte
        assertArrayEquals(new int[] {'a', 0xFFFD}, Sz.utf8DecodeAll(truncated));
    }

    @Test
    void utf8Seek_findsOffsets() {
        byte[] u = b("aé世"); // a=1B, é=2B, 世=3B
        assertEquals(0, Sz.utf8Seek(u, 0));
        assertEquals(1, Sz.utf8Seek(u, 1));
        assertEquals(3, Sz.utf8Seek(u, 2));
        assertEquals(-1, Sz.utf8Seek(u, 3));
    }

    // endregion

    // region Segmentation

    @Test
    void segment_wordbreaks() {
        byte[] u = b("Hello, 世界!"); // Latin word, punctuation, CJK run
        long[] lengths = new long[32];
        int count = Sz.segment(u, 0, u.length, Sz.SegmentKind.WORDBREAKS, lengths);
        var texts = new java.util.ArrayList<String>();
        int start = 0;
        for (int i = 0; i < count; i++) {
            texts.add(new String(u, start, (int) lengths[i], StandardCharsets.UTF_8));
            start += (int) lengths[i];
        }
        assertEquals(u.length, start); // tiling: every byte belongs to exactly one segment
        assertTrue(texts.contains("Hello"));
    }

    @Test
    void segment_graphemes() {
        byte[] u = b("éllo"); // 'e' + U+0301 combining acute => 4 grapheme clusters
        long[] lengths = new long[32];
        int count = Sz.segment(u, 0, u.length, Sz.SegmentKind.GRAPHEMES, lengths);
        long covered = 0;
        for (int i = 0; i < count; i++) covered += lengths[i];
        assertEquals(u.length, covered); // tiling: every byte belongs to exactly one cluster

        // 🇺🇸 (two regional indicators) is one grapheme cluster spanning two codepoints, so the cluster
        // count is strictly below the codepoint count.
        byte[] flag = b("Hi 🇺🇸");
        int flagClusters = Sz.segment(flag, 0, flag.length, Sz.SegmentKind.GRAPHEMES, lengths);
        assertTrue(flagClusters < Sz.utf8Count(flag)); // clusters collapse multi-codepoint sequences
    }

    // endregion

    // region Case Folding and Uncased

    @Test
    void utf8UncasedFold_fullFolding() {
        assertEquals("ss", new String(Sz.utf8UncasedFold(b("ß")), StandardCharsets.UTF_8));
        assertEquals("hello", new String(Sz.utf8UncasedFold(b("HELLO")), StandardCharsets.UTF_8));
        assertEquals("strasse", new String(Sz.utf8UncasedFold(b("Straße")), StandardCharsets.UTF_8)); // ß folds to ss
    }

    @Test
    void utf8UncasedSearch_caseless() {
        var m = Sz.utf8UncasedSearch(b("Hello WÖRLD"), b("wörld"));
        assertEquals(6, m.offset());
        assertTrue(m.length() > 0);
        assertEquals(-1, Sz.utf8UncasedSearch(b("Hello"), b("xyz")).offset());
    }

    @Test
    void utf8UncasedNeedle_reusable() {
        try (var needle = new Sz.UTF8UncasedNeedle(b("fox"))) {
            assertEquals(4, needle.searchIn(b("the FOX")).offset());
            assertEquals(0, needle.searchIn(b("Fox!")).offset());
            assertEquals(-1, needle.searchIn(b("cat")).offset());
        }
    }

    @Test
    void utf8UncasedOrder_ignoresCase() {
        assertEquals(0, Sz.utf8UncasedOrder(b("HeLLo"), b("hello")));
        assertTrue(Sz.utf8UncasedOrder(b("apple"), b("BANANA")) < 0);
    }

    // endregion

    // region Hash Extras, SHA-256 and Memory

    @Test
    void hashMultiseed_matchesPerSeed() {
        byte[] d = b("multiseed test");
        long[] seeds = {0, 1, 42, 1000};
        long[] multi = Sz.hashMultiseed(d, seeds);
        assertEquals(seeds.length, multi.length);
        for (int i = 0; i < seeds.length; i++) assertEquals(Sz.hash(d, seeds[i]), multi[i]);
    }

    @Test
    void sha256_matchesJdk() throws Exception {
        byte[] d = b("the quick brown fox");
        byte[] expected = java.security.MessageDigest.getInstance("SHA-256").digest(d);
        assertArrayEquals(expected, Sz.SHA256.hash(d));
        try (var h = new Sz.SHA256()) {
            h.update(java.util.Arrays.copyOfRange(d, 0, 5));
            h.update(java.util.Arrays.copyOfRange(d, 5, d.length));
            assertArrayEquals(expected, h.digest());
        }
    }

    @Test
    void fillRandom_deterministic() {
        byte[] a = new byte[64], bb = new byte[64], c = new byte[64];
        Sz.fillRandom(a, 12345);
        Sz.fillRandom(bb, 12345);
        Sz.fillRandom(c, 999);
        assertArrayEquals(a, bb);
        assertFalse(java.util.Arrays.equals(a, c));
    }

    @Test
    void stringsLookup_appliesTable() {
        byte[] lut = new byte[256];
        for (int i = 0; i < 256; i++) lut[i] = (byte) (i + 1);
        byte[] src = {1, 2, 3, (byte) 254};
        byte[] dst = new byte[src.length];
        Sz.stringsLookup(dst, src, lut);
        assertArrayEquals(new byte[] {2, 3, 4, (byte) 255}, dst);
        Sz.stringsLookup(dst, dst, lut); // in place
        assertArrayEquals(new byte[] {3, 4, 5, 0}, dst);
    }

    // endregion

    // region Normalization

    @Test
    void utf8Normalize_nfc_composes() {
        byte[] decomposed = {'e', (byte) 0xCC, (byte) 0x81}; // 'e' + U+0301
        assertArrayEquals(
                new byte[] {(byte) 0xC3, (byte) 0xA9}, Sz.utf8Normalize(decomposed, Sz.NormalForm.NFC)); // é U+00E9
    }

    @Test
    void utf8Normalize_nfd_decomposes() {
        byte[] precomposed = {(byte) 0xC3, (byte) 0xA9}; // é U+00E9
        assertArrayEquals(new byte[] {'e', (byte) 0xCC, (byte) 0x81}, Sz.utf8Normalize(precomposed, Sz.NormalForm.NFD));
    }

    @Test
    void utf8FindDenormalized_detectsForm() {
        byte[] precomposed = {(byte) 0xC3, (byte) 0xA9}, decomposed = {'e', (byte) 0xCC, (byte) 0x81};
        assertEquals(-1, Sz.utf8FindDenormalized(precomposed, Sz.NormalForm.NFC));
        assertEquals(1, Sz.utf8FindDenormalized(decomposed, Sz.NormalForm.NFC)); // the mark
    }

    @Test
    void utf8Normalize_nfkc_expandsCompatibilityLigature() {
        byte[] ligature = {(byte) 0xEF, (byte) 0xAC, (byte) 0x81}; // U+FB01 LATIN SMALL LIGATURE FI
        assertArrayEquals(new byte[] {'f', 'i'}, Sz.utf8Normalize(ligature, Sz.NormalForm.NFKC));
    }

    @Test
    void utf8Normalize_nfkcCasefold_foldsCase() {
        assertArrayEquals(b("strasse"), Sz.utf8Normalize(b("Straße"), Sz.NormalForm.NFKC_CASEFOLD));
    }

    @Test
    void utf8Normalize_rejectsTextWhoseBoundOverflowsInt() {
        byte[] text = new byte[Integer.MAX_VALUE / 11 + 1]; // text.length * 11 wraps past Integer.MAX_VALUE
        assertThrows(IllegalArgumentException.class, () -> Sz.utf8Normalize(text, Sz.NormalForm.NFKD, new byte[16]));
        assertThrows(ArithmeticException.class, () -> Sz.utf8Normalize(text, Sz.NormalForm.NFKD));
    }

    @Test
    void utf8Normalize_nfcOfNfdRoundTrips() {
        byte[] precomposed = {(byte) 0xC3, (byte) 0xA9}; // é U+00E9
        byte[] decomposed = Sz.utf8Normalize(precomposed, Sz.NormalForm.NFD);
        assertArrayEquals(precomposed, Sz.utf8Normalize(decomposed, Sz.NormalForm.NFC)); // NFC ∘ NFD is identity
    }

    // endregion

    // region Collections

    @Test
    void sortOrder_lexicographic() {
        var items = java.util.List.of(b("banana"), b("apple"), b("cherry"));
        assertArrayEquals(new long[] {1, 0, 2}, Sz.sortOrder(items));
        assertArrayEquals(new long[] {2, 0, 1}, Sz.sortOrder(items, true, 0, false));
    }

    @Test
    void sortOrder_uncased() {
        var items = java.util.List.of(b("Banana"), b("apple"));
        assertArrayEquals(new long[] {1, 0}, Sz.sortOrder(items, false, 0, true));
    }

    @Test
    void sortOrder_topK() {
        var items = java.util.List.of(b("d"), b("a"), b("c"), b("b"));
        assertArrayEquals(new long[] {1, 3}, Sz.sortOrder(items, false, 2, false));
    }

    @Test
    void intersect_findsMatches() {
        var a = java.util.List.of(b("a"), b("b"), b("c"));
        var bb = java.util.List.of(b("b"), b("c"), b("d"));
        long[] first = new long[3];
        long[] second = new long[3];
        int count = Sz.intersect(a, bb, first, second);
        var pairs = new java.util.HashSet<java.util.List<Long>>();
        for (int i = 0; i < count; i++) pairs.add(java.util.List.of(first[i], second[i]));
        assertEquals(2, count);
        assertTrue(pairs.contains(java.util.List.of(1L, 0L))); // "b"
        assertTrue(pairs.contains(java.util.List.of(2L, 1L))); // "c"
    }

    @Test
    void sortOrder_bufferSegments() {
        byte[] text = b("banana\napple\ncherry");
        long[] starts = {0, 7, 13};
        long[] lengths = {6, 5, 6};
        long[] order = new long[3];
        int count = Sz.sortOrder(text, starts, lengths, order, false, 0, false);
        assertEquals(3, count);
        assertArrayEquals(new long[] {1, 0, 2}, order); // apple, banana, cherry
    }

    @Test
    void sortOrder_bufferSegmentsMatchSortedCopies() {
        // More segments than the 64 the native side reads per accessor upcall.
        var words = new java.util.ArrayList<byte[]>();
        for (int i = 0; i < 100; i++) words.add(b(Integer.toString((i * 37) % 100)));
        var text = new java.io.ByteArrayOutputStream();
        long[] starts = new long[words.size()], lengths = new long[words.size()];
        for (int i = 0; i < words.size(); i++) {
            starts[i] = text.size();
            lengths[i] = words.get(i).length;
            text.writeBytes(words.get(i));
        }
        long[] order = new long[words.size()];
        assertEquals(words.size(), Sz.sortOrder(text.toByteArray(), starts, lengths, order, false, 0, false));
        assertArrayEquals(Sz.sortOrder(words), order);
    }

    @Test
    void sortOrder_bufferSegmentsRejectRangesPastText() {
        byte[] text = b("banana\napple");
        long[] order = new long[2];
        assertThrows(
                IndexOutOfBoundsException.class,
                () -> Sz.sortOrder(text, new long[] {0, 7}, new long[] {6, 6}, order, false, 0, false));
        assertThrows(
                IndexOutOfBoundsException.class,
                () -> Sz.sortOrder(text, new long[] {-1, 7}, new long[] {6, 5}, order, false, 0, false));
    }
    // endregion

    // region Iteration

    private static String str(MemorySegment segment) {
        return new String(segment.toArray(JAVA_BYTE), StandardCharsets.UTF_8);
    }

    private static java.util.List<String> toStrings(Iterable<MemorySegment> segments) {
        var out = new java.util.ArrayList<String>();
        for (MemorySegment segment : segments) out.add(str(segment));
        return out;
    }

    @Test
    void utf8Runes_matchesCodePoints() {
        String text = "héllo 世界 🦖";
        assertArrayEquals(text.codePoints().toArray(), Sz.utf8Runes(b(text)).toArray());
    }

    @Test
    void utf8Wordbreaks_tilesInput() {
        byte[] text = b("the quick fox");
        long covered = 0;
        for (MemorySegment word : Sz.utf8Wordbreaks(text)) covered += word.byteSize();
        assertEquals(text.length, covered); // tiling covers the whole input
        assertTrue(toStrings(Sz.utf8Wordbreaks(text)).contains("quick"));
    }

    @Test
    void utf8Graphemes_matchCursorAndIterable() {
        byte[] text = b("éllo!");
        int viaIterable = toStrings(Sz.utf8Graphemes(text)).size();
        int viaCursor = 0;
        var cursor = Sz.utf8Graphemes(text).cursor();
        while (cursor.next()) viaCursor++;
        assertEquals(viaCursor, viaIterable);
    }

    // endregion

    // region Splitting

    @Test
    void split_keepsEmptySegments() {
        assertEquals(java.util.List.of("a", "bb", "", "c", ""), toStrings(Sz.split(b("a,bb,,c,"), b(","))));
    }

    @Test
    void split_skipEmpty() {
        assertEquals(
                java.util.List.of("a", "b"),
                toStrings(Sz.split(b("a,,b,"), b(",")).skipEmpty()));
    }

    @Test
    void split_maxSplit() {
        assertEquals(
                java.util.List.of("a", "b", "c,d"),
                toStrings(Sz.split(b("a,b,c,d"), b(",")).withMaxSplit(2)));
        assertEquals(
                java.util.List.of("a", "b", "c", "d"),
                toStrings(Sz.split(b("a,b,c,d"), b(",")).withMaxSplit(-1)));
    }

    @Test
    void split_keepSeparator() {
        assertEquals(
                java.util.List.of("a,", "b,", "c"),
                toStrings(Sz.split(b("a,b,c"), b(",")).keepSeparator()));
    }

    @Test
    void rsplit_reverseOrder() {
        assertEquals(java.util.List.of("c", "b", "a"), toStrings(Sz.rsplit(b("a,b,c"), b(","))));
    }

    @Test
    void rsplit_maxSplit() {
        assertEquals(
                java.util.List.of("d", "a,b,c"),
                toStrings(Sz.rsplit(b("a,b,c,d"), b(",")).withMaxSplit(1)));
    }

    @Test
    void splitByteset_onByteset() {
        var separators = new Sz.Byteset().add(b("-_"));
        assertEquals(java.util.List.of("a", "b", "c"), toStrings(Sz.splitByteset(b("a-b_c"), separators)));
    }

    @Test
    void utf8SplitNewlines_yieldsLines() {
        assertEquals(java.util.List.of("a", "bb", "c", ""), toStrings(Sz.utf8SplitNewlines(b("a\r\nbb\nc\n"))));
    }

    @Test
    void utf8SplitWhitespaces_withSeparatorsRoundTrips() {
        var builder = new StringBuilder();
        for (int i = 0; i < 200; i++) builder.append('w').append(i).append(' '); // 4 batches
        String text = builder.toString();
        var rebuilt = new StringBuilder();
        for (MemorySegment part : Sz.utf8SplitWhitespaces(b(text)).withSeparators()) rebuilt.append(str(part));
        assertEquals(text, rebuilt.toString());
        assertEquals(201, toStrings(Sz.utf8SplitWhitespaces(b(text))).size());
    }

    @Test
    void matches_findsAllOffsets() {
        assertArrayEquals(
                new long[] {0, 2, 4, 6}, Sz.matches(b("abababab"), b("ab")).toArray());
    }

    @Test
    void matches_overlappingVsNot() {
        assertEquals(2, Sz.matches(b("aaaa"), b("aa")).toArray().length);
        assertEquals(3, Sz.matches(b("aaaa"), b("aa")).overlapping().toArray().length);
    }

    @Test
    void utf8UncasedMatches_caseInsensitive() {
        var offsets = Sz.utf8UncasedMatches(b("Hello hello HELLO"), b("hello")).stream()
                .map(Sz.UTF8UncasedMatch::offset)
                .toList();
        assertEquals(java.util.List.of(0L, 6L, 12L), offsets);
    }

    @Test
    void emptyNeedle_matchesEveryBoundary() {
        long[] everyOffset = {0, 1, 2, 3};
        assertArrayEquals(everyOffset, Sz.matches(b("abc"), b("")).toArray());
        assertArrayEquals(everyOffset, Sz.matches(b("abc"), b("")).overlapping().toArray());
        var uncased = Sz.utf8UncasedMatches(b("aé"), b("")); // "é" takes two bytes
        for (var matches : java.util.List.of(uncased, uncased.overlapping())) {
            assertArrayEquals(
                    new long[] {0, 1, 3},
                    matches.stream().mapToLong(Sz.UTF8UncasedMatch::offset).toArray());
            assertTrue(matches.stream().allMatch(match -> match.length() == 0));
        }
        byte[] truncated = {'a', (byte) 0xE4, (byte) 0xB8}; // a truncated three-byte rune is one step
        assertArrayEquals(
                new long[] {0, 1, 3},
                Sz.utf8UncasedMatches(truncated, new byte[0]).stream()
                        .mapToLong(Sz.UTF8UncasedMatch::offset)
                        .toArray());
    }

    @Test
    void partition_splitsAtFirst() {
        var partition = Sz.partition(b("key=value=tail"), b("="));
        assertEquals("key", str(partition.before()));
        assertEquals("=", str(partition.separator()));
        assertEquals("value=tail", str(partition.after()));
    }

    @Test
    void rpartition_splitsAtLast() {
        var partition = Sz.rpartition(b("a/b/c"), b("/"));
        assertEquals("a/b", str(partition.before()));
        assertEquals("/", str(partition.separator()));
        assertEquals("c", str(partition.after()));
    }

    @Test
    void rsplit_keepSeparatorKeepsLeading() {
        assertEquals(
                java.util.List.of(",c", ",b", "a"),
                toStrings(Sz.rsplit(b("a,b,c"), b(",")).keepSeparator()));
    }

    @Test
    void split_maxSplitZeroOrEmptySeparatorYieldsWhole() {
        assertEquals(
                java.util.List.of("a,b,c"),
                toStrings(Sz.split(b("a,b,c"), b(",")).withMaxSplit(0)));
        assertEquals(java.util.List.of("a,b,c"), toStrings(Sz.split(b("a,b,c"), b(""))));
        assertEquals(java.util.List.of("a,b,c"), toStrings(Sz.rsplit(b("a,b,c"), b(""))));
    }

    @Test
    void utf8SplitWhitespaces_skipEmpty() {
        assertEquals(
                java.util.List.of("the", "quick"),
                toStrings(Sz.utf8SplitWhitespaces(b("  the   quick  ")).skipEmpty()));
    }

    @Test
    void utf8SplitDelimiters_onlySeparators() {
        assertEquals(
                java.util.List.of("-", "."),
                toStrings(Sz.utf8SplitDelimiters(b("a-b.c")).onlySeparators()));
    }

    @Test
    void utf8Wordbreaks_refillsAcrossBatches() {
        var builder = new StringBuilder();
        for (int i = 0; i < 200; i++) builder.append('w').append(i).append(' ');
        byte[] text = b(builder.toString());
        int count = 0;
        var cursor = Sz.utf8Wordbreaks(text).cursor();
        while (cursor.next()) if (cursor.length() > 0 && text[(int) cursor.startOffset()] == (byte) 'w') count++;
        assertEquals(200, count); // forces multiple 64-entry batch refills on the JVM side
    }

    @Test
    void split_overNativeSegmentIsZeroCopy() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment text = arena.allocate(6);
            MemorySegment.copy(b("a,bb,c"), 0, text, JAVA_BYTE, 0, 6);
            MemorySegment separator = arena.allocate(1);
            separator.set(JAVA_BYTE, 0, (byte) ',');

            var parts = new java.util.ArrayList<String>();
            for (MemorySegment part : Sz.split(text, separator)) parts.add(str(part));
            assertEquals(java.util.List.of("a", "bb", "c"), parts);

            // The yielded slices point into the caller's own native memory — no copy was made.
            var cursor = Sz.split(text, separator).cursor();
            assertTrue(cursor.next());
            assertEquals(text.address(), cursor.current().address());
        }
    }

    @Test
    void utf8Wordbreaks_overNativeSegment() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment text = arena.allocate(13);
            MemorySegment.copy(b("the quick fox"), 0, text, JAVA_BYTE, 0, 13);
            var words = new java.util.ArrayList<String>();
            for (MemorySegment word : Sz.utf8Wordbreaks(text)) words.add(str(word));
            assertTrue(words.contains("quick"));
        }
    }

    @Test
    void matches_overNativeSegment() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment haystack = arena.allocate(8);
            MemorySegment.copy(b("abababab"), 0, haystack, JAVA_BYTE, 0, 8);
            MemorySegment needle = arena.allocate(2);
            MemorySegment.copy(b("ab"), 0, needle, JAVA_BYTE, 0, 2);
            assertArrayEquals(
                    new long[] {0, 2, 4, 6}, Sz.matches(haystack, needle).toArray());
        }
    }

    @Test
    void utf8UncasedMatches_overlappingStaysCodepointAligned() {
        assertEquals(
                3,
                Sz.utf8UncasedMatches(b("AAAA"), b("aa")).overlapping().stream().count());
        var offsets = Sz.utf8UncasedMatches(b("ÄÄÄ"), b("ä")).overlapping().stream()
                .map(Sz.UTF8UncasedMatch::offset)
                .toList();
        assertEquals(java.util.List.of(0L, 2L, 4L), offsets); // each Ä is two bytes
    }

    // endregion

}
