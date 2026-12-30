/**
 *  @brief Unit tests for the StringZilla C# bindings.
 *  @file csharp/tests/StringZillaTests.cs
 *  @author Ash Vardanian
 */
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using StringZilla;
using Xunit;

public class StringZillaTests {
    private static byte[] B(string s) => Encoding.UTF8.GetBytes(s);

    [Theory]
    [InlineData("the quick brown fox", "quick")]
    [InlineData("the quick brown fox", "fox")]
    [InlineData("the quick brown fox", "the")]
    [InlineData("the quick brown fox", "cat")]
    [InlineData("aaaaa", "aa")]
    [InlineData("héllo wörld", "wör")]
    [InlineData("", "x")]
    public void Find_MatchesMemoryExtensions(string hay, string needle) {
        byte[] h = B(hay), n = B(needle);
        Assert.Equal(h.AsSpan().IndexOf(n), (int)Sz.Find(h, n));
    }

    [Theory]
    [InlineData("the quick brown fox the", "the")]
    [InlineData("aaaaa", "aa")]
    [InlineData("abc", "z")]
    public void RFind_MatchesMemoryExtensions(string hay, string needle) {
        byte[] h = B(hay), n = B(needle);
        Assert.Equal(h.AsSpan().LastIndexOf(n), (int)Sz.RFind(h, n));
    }

    [Fact]
    public void FindByte_MatchesMemoryExtensions() {
        byte[] h = B("the quick brown fox");
        Assert.Equal(h.AsSpan().IndexOf((byte)'q'), (int)Sz.FindByte(h, (byte)'q'));
        Assert.Equal(h.AsSpan().LastIndexOf((byte)'o'), (int)Sz.RFindByte(h, (byte)'o'));
        Assert.Equal(-1, Sz.FindByte(h, (byte)'Z'));
    }

    [Fact]
    public void Equal_MatchesSequenceEqual() {
        Assert.True(Sz.Equal(B("abc"), B("abc")));
        Assert.False(Sz.Equal(B("abc"), B("abd")));
        Assert.False(Sz.Equal(B("abc"), B("abcd")));
        Assert.True(Sz.Equal(B(""), B("")));
    }

    [Theory]
    [InlineData("abc", "abc")]
    [InlineData("abc", "abd")]
    [InlineData("abc", "ab")]
    [InlineData("abc", "abcd")]
    [InlineData("b", "a")]
    public void Compare_SignMatchesSequenceCompareTo(string a, string b) {
        Assert.Equal(Math.Sign(B(a).AsSpan().SequenceCompareTo(B(b))), Math.Sign(Sz.Order(B(a), B(b))));
    }

    [Fact]
    public void Hash_IsDeterministicAndSeedSensitive() {
        byte[] data = B("the quick brown fox jumps over the lazy dog");
        Assert.Equal(Sz.Hash(data), Sz.Hash(data));
        Assert.Equal(Sz.Hash(data, 42), Sz.Hash(data, 42));
        Assert.NotEqual(Sz.Hash(data, 0), Sz.Hash(data, 42));
    }

    [Fact]
    public void Hasher_Streaming_EqualsOneShot() {
        byte[] data = B("the quick brown fox jumps over the lazy dog");
        using var h = new Hasher(seed: 7);
        h.Update(data.AsSpan(0, 10));
        h.Update(data.AsSpan(10));
        Assert.Equal(Sz.Hash(data, 7), h.Digest());
        Assert.Equal(h.Digest(), h.Digest()); // digest is non-mutating
    }

    [Fact]
    public void Bytesum_EqualsManualSum() {
        byte[] data = B("StringZilla ÿþ");
        ulong expected = 0;
        foreach (byte x in data) expected += x;
        Assert.Equal(expected, Sz.Bytesum(data));
    }

    [Fact]
    public void Byteset_AddContains_AndSearch() {
        var set = Byteset.FromBytes(B("aeiou"));
        Assert.True(set.Contains((byte)'e'));
        Assert.False(set.Contains((byte)'z'));

        byte[] h = B("rhythm xy z aei");
        Assert.Equal(h.AsSpan().IndexOfAny(B("aeiou")), (int)Sz.FindByteset(h, ref set));
        Assert.Equal(h.AsSpan().LastIndexOfAny(B("aeiou")), (int)Sz.RFindByteset(h, ref set));
    }

    [Fact]
    public void Metadata_IsPopulated() {
        Assert.Equal("serial", Sz.CapabilitiesName(1));
    }

    [Fact]
    public void Capabilities_EnabledIsDetectedAndCompiledWithSerial() {
        Device cpu = Device.CPU;
        ulong enabled = cpu.CapabilitiesEnabled;
        Assert.Equal(1UL, enabled & 1);
        Assert.Equal(enabled, cpu.CapabilitiesDetected & cpu.CapabilitiesCompiled);
    }

    [Fact]
    public void Devices_RefuseOrdinalsPastTheLastAndCPUOnlyCalls() {
        Assert.Equal(1UL, Device.CountDevices(DeviceKind.CPU));
        Assert.Throws<StatusException>(() => new Device(DeviceKind.CPU, 1));
        Device.CPU.ConfigureThread(Device.CPU.CapabilitiesEnabled);
        foreach (DeviceKind kind in new[] { DeviceKind.CUDA, DeviceKind.ROCm, DeviceKind.Metal }) {
            ulong count = Device.CountDevices(kind);
            Assert.Throws<StatusException>(() => new Device(kind, count));
            if (count == 0) continue;
            Device gpu = new(kind, 0);
            Assert.Equal(0UL, gpu.CapabilitiesCompiled & ((1UL << 48) - 1));
            Assert.Throws<MissingKernelException>(() => gpu.ConfigureThread(ulong.MaxValue));
        }
    }

    #region Codepoints

    [Fact]
    public void UTF8Count_MatchesRuneCount() {
        string s = "héllo, 世界 🦖";
        long expected = 0;
        foreach (var _ in s.EnumerateRunes()) expected++;
        Assert.Equal(expected, Sz.UTF8Count(B(s)));
        // Codepoint counts are scalar-value counts, independent of the Unicode version.
        Assert.Equal(4, Sz.UTF8Count(B("你好世界"))); // four CJK ideographs
        Assert.Equal(6, Sz.UTF8Count(B("Hello🌍"))); // 5 ASCII + one astral emoji
    }

    [Fact]
    public void UTF8DecodeAll_MatchesRuneScalars() {
        string s = "AÉ世🦖";
        var expected = new List<int>();
        foreach (var r in s.EnumerateRunes()) expected.Add(r.Value);
        Assert.Equal(expected, Sz.UTF8DecodeAll(B(s)).ToList());

        byte[] truncated = { (byte)'a', 0xE2, 0x82 }; // "€" missing its last byte
        Assert.Equal(new[] { 'a', 0xFFFD }, Sz.UTF8DecodeAll(truncated));
        var enumerated = new List<int>();
        foreach (var rune in Sz.UTF8Runes(truncated)) enumerated.Add(rune.Value);
        Assert.Equal(new[] { 'a', 0xFFFD }, enumerated);
    }

    [Fact]
    public void UTF8Seek_FindsCodepointOffsets() {
        byte[] u = B("aé世"); // a=1B, é=2B, 世=3B
        Assert.Equal(0, Sz.UTF8Seek(u, 0));
        Assert.Equal(1, Sz.UTF8Seek(u, 1));
        Assert.Equal(3, Sz.UTF8Seek(u, 2));
        Assert.Equal(-1, Sz.UTF8Seek(u, 3));
    }

    #endregion

    #region Segmentation

    [Fact]
    public void Segment_Wordbreaks_TilesMixedScriptText() {
        byte[] u = B("Hello, 世界!"); // Latin word, punctuation, CJK run
        Span<long> lengths = stackalloc long[32];
        int count = Sz.Segment(u, Sz.SegmentKind.Wordbreaks, lengths);
        var texts = new List<string>();
        int start = 0;
        for (int i = 0; i < count; i++) {
            texts.Add(Encoding.UTF8.GetString(u, start, (int)lengths[i]));
            start += (int)lengths[i];
        }
        Assert.Equal(u.Length, start); // tiling: every byte belongs to exactly one segment
        Assert.Contains("Hello", texts);
    }

    [Fact]
    public void Segment_Graphemes_CombiningMarkIsOneCluster() {
        byte[] u = B("éllo"); // e + combining acute, then l l o => 4 grapheme clusters
        Span<long> lengths = stackalloc long[32];
        int count = Sz.Segment(u, Sz.SegmentKind.Graphemes, lengths);
        long covered = 0;
        for (int i = 0; i < count; i++) covered += lengths[i];
        Assert.Equal((long)u.Length, covered); // tiling: every byte belongs to exactly one cluster

        // 🇺🇸 (two regional indicators) is one grapheme cluster spanning two codepoints, so the cluster
        // count is strictly below the codepoint count; explicit escapes avoid editor re-normalization.
        byte[] flag = B("Hi \U0001F1FA\U0001F1F8");
        int flagClusters = Sz.Segment(flag, Sz.SegmentKind.Graphemes, lengths);
        Assert.True(flagClusters < Sz.UTF8Count(flag)); // clusters collapse multi-codepoint sequences
    }

    #endregion

    #region Case Folding and Uncased

    [Fact]
    public void UTF8UncasedFold_FullFolding() {
        Assert.Equal("ss", Encoding.UTF8.GetString(Sz.UTF8UncasedFold(B("ß"))));
        Assert.Equal("hello", Encoding.UTF8.GetString(Sz.UTF8UncasedFold(B("HELLO"))));
        Assert.Equal("strasse", Encoding.UTF8.GetString(Sz.UTF8UncasedFold(B("Straße")))); // ß folds to ss
    }

    [Fact]
    public void UTF8UncasedSearch_CaselessMatch() {
        byte[] hay = B("Hello WÖRLD");
        long off = Sz.UTF8UncasedSearch(hay, B("wörld"), out long ml);
        Assert.Equal(6, off);
        Assert.True(ml > 0);
        Assert.Equal(-1, Sz.UTF8UncasedSearch(hay, B("xyz"), out _));
    }

    [Fact]
    public void UTF8UncasedNeedle_ReusableSearch() {
        using var needle = new UTF8UncasedNeedle(B("fox"));
        Assert.Equal(4, needle.SearchIn(B("the FOX"), out _));
        Assert.Equal(0, needle.SearchIn(B("Fox!"), out _));
        Assert.Equal(-1, needle.SearchIn(B("cat"), out _));
    }

    [Fact]
    public void UTF8UncasedOrder_IgnoresCase() {
        Assert.Equal(0, Sz.UTF8UncasedOrder(B("HeLLo"), B("hello")));
        Assert.True(Sz.UTF8UncasedOrder(B("apple"), B("BANANA")) < 0);
    }

    #endregion

    #region Hash Extras, SHA-256 and Memory

    [Fact]
    public void HashMultiseed_MatchesPerSeedHash() {
        byte[] d = B("multiseed test");
        ulong[] seeds = { 0, 1, 42, 1000 };
        ulong[] multi = Sz.HashMultiseed(d, seeds);
        Assert.Equal(seeds.Length, multi.Length);
        for (int i = 0; i < seeds.Length; i++)
            Assert.Equal(Sz.Hash(d, seeds[i]), multi[i]);
    }

    [Fact]
    public void SHA256_MatchesBcl() {
        byte[] d = B("the quick brown fox");
        byte[] expected = System.Security.Cryptography.SHA256.HashData(d);
        Assert.Equal(expected, SHA256.Hash(d));
        using var h = new SHA256();
        h.Update(d.AsSpan(0, 5));
        h.Update(d.AsSpan(5));
        Assert.Equal(expected, h.Digest());
    }

    [Fact]
    public void FillRandom_IsDeterministic() {
        var a = new byte[64];
        var b = new byte[64];
        Sz.FillRandom(a, 12345);
        Sz.FillRandom(b, 12345);
        Assert.Equal(a, b);
        var c = new byte[64];
        Sz.FillRandom(c, 999);
        Assert.NotEqual(a, c);
    }

    [Fact]
    public void StringsLookup_AppliesTable() {
        var lut = new byte[256];
        for (int i = 0; i < 256; i++) lut[i] = (byte)(i + 1);
        byte[] src = { 1, 2, 3, 254 };
        var dst = new byte[src.Length];
        Sz.StringsLookup(dst, src, lut);
        Assert.Equal(new byte[] { 2, 3, 4, 255 }, dst);
        Sz.StringsLookup(dst, dst, lut); // in place
        Assert.Equal(new byte[] { 3, 4, 5, 0 }, dst);
    }

    #endregion

    #region Normalization

    [Fact]
    public void UTF8Normalize_NFC_Composes() {
        byte[] decomposed = { (byte)'e', 0xCC, 0x81 }; // 'e' + U+0301
        Assert.Equal(new byte[] { 0xC3, 0xA9 }, Sz.UTF8Normalize(decomposed, Sz.NormalForm.NFC)); // é U+00E9
    }

    [Fact]
    public void UTF8Normalize_NFD_Decomposes() {
        byte[] precomposed = { 0xC3, 0xA9 }; // é U+00E9
        Assert.Equal(new byte[] { (byte)'e', 0xCC, 0x81 }, Sz.UTF8Normalize(precomposed, Sz.NormalForm.NFD));
    }

    [Fact]
    public void UTF8FindDenormalized_DetectsForm() {
        Assert.Equal(-1, Sz.UTF8FindDenormalized(new byte[] { 0xC3, 0xA9 }, Sz.NormalForm.NFC));
        Assert.Equal(1, Sz.UTF8FindDenormalized(new byte[] { (byte)'e', 0xCC, 0x81 }, Sz.NormalForm.NFC)); // the mark
    }

    [Fact]
    public void UTF8Normalize_NFKC_ExpandsCompatibilityLigature() {
        byte[] ligature = { 0xEF, 0xAC, 0x81 }; // U+FB01 LATIN SMALL LIGATURE FI
        Assert.Equal(new byte[] { (byte)'f', (byte)'i' }, Sz.UTF8Normalize(ligature, Sz.NormalForm.NFKC));
    }

    [Fact]
    public void UTF8Normalize_NFKCCasefold_FoldsCase() {
        Assert.Equal(B("strasse"), Sz.UTF8Normalize(B("Straße"), Sz.NormalForm.NFKCCasefold));
    }

    [Fact]
    public void UTF8Normalize_NFCOfNFDRoundTrips() {
        byte[] precomposed = { 0xC3, 0xA9 }; // é U+00E9
        byte[] decomposed = Sz.UTF8Normalize(precomposed, Sz.NormalForm.NFD);
        Assert.Equal(precomposed, Sz.UTF8Normalize(decomposed, Sz.NormalForm.NFC)); // NFC ∘ NFD is identity here
    }

    [Fact]
    public void UTF8Normalize_RejectsTextWhoseBoundOverflowsInt() {
        byte[] text = new byte[int.MaxValue / 11 + 1]; // text.Length * 11 wraps past int.MaxValue
        Assert.Throws<ArgumentException>(() => Sz.UTF8Normalize(text, Sz.NormalForm.NFKD, new byte[16]));
        Assert.Throws<OverflowException>(() => Sz.UTF8Normalize(text, Sz.NormalForm.NFKD));
    }

    #endregion

    #region Collections

    [Fact]
    public void SortOrder_SortsLexicographically() {
        var items = new[] { B("banana"), B("apple"), B("cherry") };
        Assert.Equal(new long[] { 1, 0, 2 }, Sz.SortOrder(items));
        Assert.Equal(new long[] { 2, 0, 1 }, Sz.SortOrder(items, reverse: true));
    }

    [Fact]
    public void SortOrder_Uncased() {
        var items = new[] { B("Banana"), B("apple") };
        Assert.Equal(new long[] { 1, 0 }, Sz.SortOrder(items, uncased: true));
    }

    [Fact]
    public void SortOrder_TopK() {
        var items = new[] { B("d"), B("a"), B("c"), B("b") };
        Assert.Equal(new long[] { 1, 3 }, Sz.SortOrder(items, top: 2));
    }

    [Fact]
    public void SortOrder_Segments_MatchesSortedCopies() {
        // More segments than the 64 the native side reads per accessor call.
        var words = new List<byte[]>();
        for (int i = 0; i < 100; i++) words.Add(B(((i * 37) % 100).ToString()));
        var text = new List<byte>();
        long[] starts = new long[words.Count], lengths = new long[words.Count];
        for (int i = 0; i < words.Count; i++) {
            starts[i] = text.Count;
            lengths[i] = words[i].Length;
            text.AddRange(words[i]);
        }
        long[] order = new long[words.Count];
        Assert.Equal(words.Count, Sz.SortOrder(text.ToArray(), starts, lengths, order));
        Assert.Equal(Sz.SortOrder(words), order);
    }

    [Fact]
    public void Intersect_FindsMatches() {
        var a = new[] { B("a"), B("b"), B("c") };
        var b = new[] { B("b"), B("c"), B("d") };
        Span<long> first = stackalloc long[3];
        Span<long> second = stackalloc long[3];
        int count = Sz.Intersect(a, b, first, second);
        var pairs = new HashSet<(long, long)>();
        for (int i = 0; i < count; i++) pairs.Add((first[i], second[i]));
        Assert.Equal(2, count);
        Assert.Contains((1L, 0L), pairs); // "b"
        Assert.Contains((2L, 1L), pairs); // "c"
    }
    #endregion

    #region Iteration

    [Fact]
    public void UTF8Runes_MatchesEnumerateRunes() {
        string s = "héllo, 世界 🦖";
        var expected = new List<int>();
        foreach (var r in s.EnumerateRunes()) expected.Add(r.Value);
        var actual = new List<int>();
        foreach (var r in Sz.UTF8Runes(B(s))) actual.Add(r.Value);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void UTF8Wordbreaks_TilesInput() {
        byte[] u = B("Hello, 世界 🦖"); // Latin, CJK, and an astral emoji
        var words = new List<string>();
        long covered = 0;
        foreach (var w in Sz.UTF8Wordbreaks(u)) {
            words.Add(Encoding.UTF8.GetString(w));
            covered += w.Length;
        }
        Assert.Equal((long)u.Length, covered); // tiling covers the whole input
        Assert.Contains("Hello", words);
    }

    [Fact]
    public void UTF8Graphemes_MatchesSegmentPrimitive() {
        byte[] u = B("éllo, world!");
        var viaEnumerator = new List<int>();
        foreach (var g in Sz.UTF8Graphemes(u)) viaEnumerator.Add(g.Length);
        Span<long> lengths = stackalloc long[64];
        int count = Sz.Segment(u, Sz.SegmentKind.Graphemes, lengths);
        Assert.Equal(count, viaEnumerator.Count);
        for (int i = 0; i < count; i++) Assert.Equal((int)lengths[i], viaEnumerator[i]);
    }

    [Fact]
    public void UTF8Wordbreaks_RefillsAcrossBatches() {
        var builder = new StringBuilder();
        for (int i = 0; i < 200; i++) builder.Append('w').Append(i).Append(' ');
        byte[] u = B(builder.ToString());
        int wordCount = 0;
        foreach (var word in Sz.UTF8Wordbreaks(u))
            if (word.Length > 0 && word[0] == (byte)'w') wordCount++;
        Assert.Equal(200, wordCount); // forces multiple 64-entry batch refills
    }

    [Fact]
    public void UTF8Runes_RefillsBeyondBatch() {
        var builder = new StringBuilder();
        for (int i = 0; i < 200; i++) builder.Append('世'); // 200 multibyte codepoints > one 64-rune batch
        int count = 0;
        foreach (var rune in Sz.UTF8Runes(B(builder.ToString()))) {
            Assert.Equal(0x4E16, rune.Value);
            count++;
        }
        Assert.Equal(200, count);
    }

    #endregion

    #region Splitting

    private static List<string> SplitToList(SplitEnumerable splits) {
        var parts = new List<string>();
        foreach (var part in splits) parts.Add(Encoding.UTF8.GetString(part));
        return parts;
    }

    [Fact]
    public void Split_KeepsEmptySegments() {
        Assert.Equal(new[] { "a", "bb", "", "c", "" }, SplitToList(Sz.Split(B("a,bb,,c,"), ","u8)));
    }

    [Fact]
    public void Split_SkipEmpty() {
        Assert.Equal(new[] { "a", "b" }, SplitToList(Sz.Split(B("a,,b,"), ","u8).SkipEmpty()));
    }

    [Fact]
    public void Split_MaxSplit() {
        Assert.Equal(new[] { "a", "b", "c,d" }, SplitToList(Sz.Split(B("a,b,c,d"), ","u8).WithMaxSplit(2)));
        Assert.Equal(new[] { "a", "b", "c", "d" }, SplitToList(Sz.Split(B("a,b,c,d"), ","u8).WithMaxSplit(-1)));
    }

    [Fact]
    public void Split_KeepSeparator() {
        Assert.Equal(new[] { "a,", "b,", "c" }, SplitToList(Sz.Split(B("a,b,c"), ","u8).KeepSeparator()));
    }

    [Fact]
    public void RSplit_ReverseOrder() {
        Assert.Equal(new[] { "c", "b", "a" }, SplitToList(Sz.RSplit(B("a,b,c"), ","u8)));
    }

    [Fact]
    public void RSplit_MaxSplitKeepsLeftRemainder() {
        Assert.Equal(new[] { "d", "a,b,c" }, SplitToList(Sz.RSplit(B("a,b,c,d"), ","u8).WithMaxSplit(1)));
    }

    [Fact]
    public void SplitByteset_OnByteset() {
        Assert.Equal(new[] { "a", "b", "c" }, SplitToList(Sz.SplitByteset(B("a-b_c"), Byteset.FromBytes("-_"u8))));
    }

    [Fact]
    public void Matches_FindsAllOffsets() {
        var offsets = new List<long>();
        foreach (long at in Sz.Matches(B("abababab"), "ab"u8)) offsets.Add(at);
        Assert.Equal(new long[] { 0, 2, 4, 6 }, offsets);
    }

    [Fact]
    public void Matches_OverlappingVsNot() {
        int nonOverlapping = 0;
        foreach (var _ in Sz.Matches(B("aaaa"), "aa"u8)) nonOverlapping++;
        int overlapping = 0;
        foreach (var _ in Sz.Matches(B("aaaa"), "aa"u8).Overlapping()) overlapping++;
        Assert.Equal(2, nonOverlapping);
        Assert.Equal(3, overlapping);
    }

    [Fact]
    public void UTF8SplitNewlines_YieldsLines() {
        var lines = new List<string>();
        foreach (var line in Sz.UTF8SplitNewlines(B("a\r\nbb\nc\n"))) lines.Add(Encoding.UTF8.GetString(line));
        Assert.Equal(new[] { "a", "bb", "c", "" }, lines);
    }

    [Fact]
    public void UTF8SplitWhitespaces_SkipEmptyDropsRuns() {
        var words = new List<string>();
        foreach (var word in Sz.UTF8SplitWhitespaces(B("  the   quick  ")).SkipEmpty())
            words.Add(Encoding.UTF8.GetString(word));
        Assert.Equal(new[] { "the", "quick" }, words);
    }

    [Fact]
    public void UTF8SplitWhitespaces_WithSeparatorsRoundTrips() {
        var builder = new StringBuilder();
        for (int i = 0; i < 200; i++) builder.Append('w').Append(i).Append(' '); // 4 token batches
        string text = builder.ToString();
        var rebuilt = new StringBuilder();
        foreach (var part in Sz.UTF8SplitWhitespaces(B(text)).WithSeparators())
            rebuilt.Append(Encoding.UTF8.GetString(part));
        Assert.Equal(text, rebuilt.ToString());
        int fields = 0;
        foreach (var _ in Sz.UTF8SplitWhitespaces(B(text))) fields++;
        Assert.Equal(201, fields);
    }

    [Fact]
    public void RSplit_KeepSeparatorKeepsLeading() {
        Assert.Equal(new[] { ",c", ",b", "a" }, SplitToList(Sz.RSplit(B("a,b,c"), ","u8).KeepSeparator()));
    }

    [Fact]
    public void Split_MaxSplitZeroOrEmptySeparatorYieldsWhole() {
        Assert.Equal(new[] { "a,b,c" }, SplitToList(Sz.Split(B("a,b,c"), ","u8).WithMaxSplit(0)));
        Assert.Equal(new[] { "a,b,c" }, SplitToList(Sz.Split(B("a,b,c"), default)));
        Assert.Equal(new[] { "a,b,c" }, SplitToList(Sz.RSplit(B("a,b,c"), default)));
    }

    [Fact]
    public void UTF8SplitDelimiters_OnlySeparatorsYieldsEachDelimiter() {
        var separators = new List<string>();
        foreach (var run in Sz.UTF8SplitDelimiters(B("a-b.c")).OnlySeparators())
            separators.Add(Encoding.UTF8.GetString(run));
        Assert.Equal(new[] { "-", "." }, separators);
    }

    #endregion

    #region Uncased Matching, Partition, and Segment Sorting

    [Fact]
    public void UTF8UncasedMatches_FindsCaseInsensitive() {
        var offsets = new List<long>();
        foreach (var match in Sz.UTF8UncasedMatches(B("Hello hello HELLO"), "hello"u8))
            offsets.Add(match.Offset);
        Assert.Equal(new long[] { 0, 6, 12 }, offsets);
    }

    [Fact]
    public void UTF8UncasedMatches_ReportsFoldedLength() {
        // "ß" (U+00DF, two bytes at offset 4) folds to "ss"; searching "SS" matches it.
        var matches = new List<(long Offset, long Length)>();
        foreach (var match in Sz.UTF8UncasedMatches(B("Straße"), "SS"u8))
            matches.Add((match.Offset, match.Length));
        Assert.Single(matches);
        Assert.Equal(4, matches[0].Offset);
        Assert.Equal(2, matches[0].Length);
    }

    [Fact]
    public void UTF8UncasedMatches_OverlappingStaysCodepointAligned() {
        int overlapping = 0;
        foreach (var _ in Sz.UTF8UncasedMatches(B("AAAA"), "aa"u8).Overlapping()) overlapping++;
        Assert.Equal(3, overlapping); // "aa" at 0,1,2

        // Multibyte (each Ä is two bytes): overlapping advances by a codepoint, so offsets stay aligned.
        var offsets = new List<long>();
        foreach (var match in Sz.UTF8UncasedMatches(B("ÄÄÄ"), "ä"u8).Overlapping()) offsets.Add(match.Offset);
        Assert.Equal(new long[] { 0, 2, 4 }, offsets);
    }

    [Fact]
    public void EmptyNeedle_MatchesEveryBoundary() {
        var offsets = new List<long>();
        foreach (long at in Sz.Matches(B("abc"), default)) offsets.Add(at);
        foreach (long at in Sz.Matches(B("abc"), default).Overlapping()) offsets.Add(at);
        Assert.Equal(new long[] { 0, 1, 2, 3, 0, 1, 2, 3 }, offsets);

        // Uncased matches start on codepoint boundaries, and "é" takes two bytes.
        var matches = new List<(long, long)>();
        foreach (var match in Sz.UTF8UncasedMatches(B("aé"), default)) matches.Add((match.Offset, match.Length));
        foreach (var match in Sz.UTF8UncasedMatches(B("aé"), default).Overlapping())
            matches.Add((match.Offset, match.Length));
        Assert.Equal(new (long, long)[] { (0, 0), (1, 0), (3, 0), (0, 0), (1, 0), (3, 0) }, matches);

        offsets.Clear(); // a truncated three-byte rune is one step
        foreach (var match in Sz.UTF8UncasedMatches(new byte[] { (byte)'a', 0xE4, 0xB8 }, default))
            offsets.Add(match.Offset);
        Assert.Equal(new long[] { 0, 1, 3 }, offsets);
    }

    [Fact]
    public void Partition_SplitsAtFirst() {
        var (before, separator, after) = Sz.Partition(B("key=value=tail"), "="u8);
        Assert.Equal("key", Encoding.UTF8.GetString(before));
        Assert.Equal("=", Encoding.UTF8.GetString(separator));
        Assert.Equal("value=tail", Encoding.UTF8.GetString(after));
    }

    [Fact]
    public void RPartition_SplitsAtLast() {
        var (before, separator, after) = Sz.RPartition(B("a/b/c"), "/"u8);
        Assert.Equal("a/b", Encoding.UTF8.GetString(before));
        Assert.Equal("/", Encoding.UTF8.GetString(separator));
        Assert.Equal("c", Encoding.UTF8.GetString(after));
    }

    [Fact]
    public void Partition_MissingSeparatorKeepsWhole() {
        var (before, separator, after) = Sz.Partition(B("nodelim"), "="u8);
        Assert.Equal("nodelim", Encoding.UTF8.GetString(before));
        Assert.True(separator.IsEmpty);
        Assert.True(after.IsEmpty);
    }

    [Fact]
    public void SortOrder_SortsBufferSegments() {
        byte[] text = B("banana\napple\ncherry");
        Span<long> starts = stackalloc long[] { 0, 7, 13 };
        Span<long> lengths = stackalloc long[] { 6, 5, 6 };
        Span<long> order = stackalloc long[3];
        int count = Sz.SortOrder(text, starts, lengths, order);
        Assert.Equal(3, count);
        Assert.Equal(new long[] { 1, 0, 2 }, order.ToArray()); // apple, banana, cherry
    }

    [Fact]
    public void SortOrder_RejectsSegmentsPastText() {
        byte[] text = B("banana\napple");
        long[] order = new long[2];
        Assert.Throws<ArgumentOutOfRangeException>(() => Sz.SortOrder(text, new long[] { 0, 7 }, new long[] { 6, 6 }, order));
        Assert.Throws<ArgumentOutOfRangeException>(() => Sz.SortOrder(text, new long[] { -1, 7 }, new long[] { 6, 5 }, order));
    }

    #endregion

}
