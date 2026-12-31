/**
 *  @file csharp/StringZilla.cs
 *  @author Ash Vardanian
 *  @date June 29, 2026
 *  @brief Zero-copy .NET bindings for the StringZilla core C library.
 *
 *  Exposes the core single-string operations over UTF-8 byte spans:
 *
 *  - Search: `Find`, `RFind`, and byte-set search
 *  - Comparison: `Equal` and `Order`
 *  - Hashing: `Hash`, `Bytesum`, incremental `Hasher`, and `SHA256`
 *  - UTF-8: codepoint count/seek/decode, segmentation, case folding, and normalization
 *  - Collections: `SortOrder` and `Intersect`
 *
 *  All offsets are UTF-8 byte offsets. The zero-copy surface is `ReadOnlySpan<byte>`;
 *  see the README for details.
 */

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

namespace StringZilla;

/// <summary>Core StringZilla operations: search, compare, hash, and memory primitives.</summary>
public static unsafe class Sz {
    #region Searching

    /// <summary>First byte offset of <paramref name="needle"/> in <paramref name="haystack"/>, or -1.</summary>
    /// <remarks>Like <see cref="System.MemoryExtensions.IndexOf{T}(System.ReadOnlySpan{T},System.ReadOnlySpan{T})"/>,
    /// SIMD-accelerated for large inputs. Keywords: find, search, substring, indexof.</remarks>
    public static long Find(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle) {
        if (needle.Length == 0) return 0;
        if (needle.Length > haystack.Length) return -1;
        fixed (byte* h = haystack)
        fixed (byte* n = needle) {
            nint r;
            Check("sz_find_best", Native.sz_find_best(
                (nint)h, (nuint)haystack.Length, (nint)n, (nuint)needle.Length, &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - h);
        }
    }

    /// <summary>Like <see cref="Find(ReadOnlySpan{byte}, ReadOnlySpan{byte})"/> from the end:
    /// the last byte offset of <paramref name="needle"/>, or -1.</summary>
    public static long RFind(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle) {
        if (needle.Length == 0) return haystack.Length;
        if (needle.Length > haystack.Length) return -1;
        fixed (byte* h = haystack)
        fixed (byte* n = needle) {
            nint r;
            Check("sz_rfind_best", Native.sz_rfind_best(
                (nint)h, (nuint)haystack.Length, (nint)n, (nuint)needle.Length, &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - h);
        }
    }

    /// <summary>Like <see cref="Find(ReadOnlySpan{byte}, ReadOnlySpan{byte})"/>, for a single
    /// byte: the first offset of <paramref name="needle"/>, or -1.</summary>
    public static long FindByte(ReadOnlySpan<byte> haystack, byte needle) {
        fixed (byte* h = haystack) {
            nint r;
            Check("sz_find_byte_best", Native.sz_find_byte_best(
                (nint)h, (nuint)haystack.Length, (nint)(&needle), &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - h);
        }
    }

    /// <summary>Like <see cref="RFind(ReadOnlySpan{byte}, ReadOnlySpan{byte})"/>, for a
    /// single byte: the last offset of <paramref name="needle"/>, or -1.</summary>
    public static long RFindByte(ReadOnlySpan<byte> haystack, byte needle) {
        fixed (byte* h = haystack) {
            nint r;
            Check("sz_rfind_byte_best", Native.sz_rfind_byte_best(
                (nint)h, (nuint)haystack.Length, (nint)(&needle), &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - h);
        }
    }

    /// <summary>First offset of any byte present in <paramref name="byteset"/>, or -1.</summary>
    public static long FindByteset(ReadOnlySpan<byte> haystack, ref Byteset byteset) {
        fixed (byte* h = haystack)
        fixed (Byteset* s = &byteset) {
            nint r;
            Check("sz_find_byteset_best", Native.sz_find_byteset_best(
                (nint)h, (nuint)haystack.Length, (nint)s, &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - h);
        }
    }

    /// <summary>Last offset of any byte present in <paramref name="byteset"/>, or -1.</summary>
    public static long RFindByteset(ReadOnlySpan<byte> haystack, ref Byteset byteset) {
        fixed (byte* h = haystack)
        fixed (Byteset* s = &byteset) {
            nint r;
            Check("sz_rfind_byteset_best", Native.sz_rfind_byteset_best(
                (nint)h, (nuint)haystack.Length, (nint)s, &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - h);
        }
    }

    #endregion

    #region Comparison

    /// <summary>Byte-wise equality.</summary>
    /// <remarks>Like <see cref="System.MemoryExtensions.SequenceEqual{T}(System.ReadOnlySpan{T},System.ReadOnlySpan{T})"/>.</remarks>
    public static bool Equal(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b) {
        if (a.Length != b.Length) return false;
        if (a.Length == 0) return true;
        int equal;
        fixed (byte* pa = a)
        fixed (byte* pb = b)
            Check("sz_equal_best", Native.sz_equal_best((nint)pa, (nint)pb, (nuint)a.Length, &equal, CPUs, nint.Zero));
        return equal != 0;
    }

    /// <summary>Lexicographic byte comparison: -1, 0, or 1.</summary>
    /// <remarks>Like <see cref="System.MemoryExtensions.SequenceCompareTo{T}(System.ReadOnlySpan{T},System.ReadOnlySpan{T})"/>.</remarks>
    public static int Order(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b) {
        int ordering;
        fixed (byte* pa = a)
        fixed (byte* pb = b)
            Check("sz_order_best", Native.sz_order_best(
                (nint)pa, (nuint)a.Length, (nint)pb, (nuint)b.Length, &ordering, CPUs, nint.Zero));
        return ordering;
    }

    #endregion

    #region Hashing

    /// <summary>Fast 64-bit AES-based hash (SMHasher-quality), with optional <paramref name="seed"/>.</summary>
    /// <remarks>Unlike <see cref="string.GetHashCode()"/>, this is stable across runs/processes and
    /// identical across all StringZilla bindings. For cryptographic hashing use <see cref="SHA256"/>.</remarks>
    public static ulong Hash(ReadOnlySpan<byte> data, ulong seed = 0) {
        ulong hash;
        fixed (byte* p = data)
            Check("sz_hash_best", Native.sz_hash_best((nint)p, (nuint)data.Length, seed, &hash, CPUs, nint.Zero));
        return hash;
    }

    /// <summary>Sum of all byte values in <paramref name="data"/> as an unsigned 64-bit
    /// integer.</summary>
    public static ulong Bytesum(ReadOnlySpan<byte> data) {
        ulong checksum;
        fixed (byte* p = data)
            Check("sz_bytesum_best", Native.sz_bytesum_best((nint)p, (nuint)data.Length, &checksum, CPUs, nint.Zero));
        return checksum;
    }

    #endregion

    #region UTF-8 Codepoints

    /// <summary>Counts Unicode scalar values (codepoints) in UTF-8 <paramref name="text"/>.</summary>
    /// <remarks>Like counting <see cref="System.Text.Rune"/>s, but SIMD-accelerated over UTF-8 bytes
    /// with no UTF-16 transcode. Keywords: codepoint, rune count, length.</remarks>
    /// <example><c>UTF8Count("你好世界"u8)</c> is 4; <c>UTF8Count("Hello🌍"u8)</c> is 6 — the astral
    /// emoji is a single scalar.</example>
    public static long UTF8Count(ReadOnlySpan<byte> text) {
        nuint count;
        fixed (byte* p = text)
            Check("sz_utf8_count_best", Native.sz_utf8_count_best((nint)p, (nuint)text.Length, &count, CPUs, nint.Zero));
        return (long)count;
    }

    /// <summary>Byte offset of the <paramref name="index"/>-th codepoint (0-based), or -1 if fewer exist.</summary>
    /// <remarks>Analogous to <see cref="string.EnumerateRunes"/> positioning, on UTF-8 bytes.</remarks>
    public static long UTF8Seek(ReadOnlySpan<byte> text, long index) {
        fixed (byte* p = text) {
            nint r;
            Check("sz_utf8_seek_best", Native.sz_utf8_seek_best(
                (nint)p, (nuint)text.Length, (nuint)index, &r, CPUs, nint.Zero));
            return r == 0 ? -1 : (long)((byte*)r - p);
        }
    }

    /// <summary>Decodes UTF-8 codepoints into <paramref name="destination"/> (one Int32 scalar each;
    /// ill-formed or truncated sequences become U+FFFD). Returns the count written, stopping early
    /// only when <paramref name="destination"/> fills.</summary>
    /// <remarks>Like <see cref="System.Text.Rune.DecodeFromUtf8"/> in bulk, SIMD-accelerated. Emitted
    /// values are valid Unicode scalars (incl. U+FFFD): wrap with <c>new Rune(cp)</c>.</remarks>
    public static int UTF8Decode(ReadOnlySpan<byte> text, Span<int> destination) => UTF8Decode(text, destination, out _);

    /// <summary>As <see cref="UTF8Decode(System.ReadOnlySpan{byte},System.Span{int})"/>, also reporting how
    /// many input bytes were consumed so callers can resume. Backs the streaming rune enumerator.</summary>
    public static int UTF8Decode(ReadOnlySpan<byte> text, Span<int> destination, out long bytesConsumed) {
        fixed (byte* p = text)
        fixed (int* d = destination) {
            nuint unpacked, consumed;
            Check("sz_utf8_decode_best", Native.sz_utf8_decode_best(
                (nint)p, (nuint)text.Length, (nint)d, (nuint)destination.Length, (nint)(&unpacked), &consumed,
                CPUs, nint.Zero));
            bytesConsumed = (long)consumed;
            return (int)unpacked;
        }
    }

    /// <summary>Allocates and returns all codepoints of <paramref name="text"/> as Int32 scalars.</summary>
    public static int[] UTF8DecodeAll(ReadOnlySpan<byte> text) {
        var runes = new int[text.Length]; // a rune per byte at most
        Array.Resize(ref runes, UTF8Decode(text, runes));
        return runes;
    }

    #endregion

    #region UTF-8 Segmentation

    /// <summary>A tiling segmentation: every byte lands in exactly one segment.</summary>
    public enum SegmentKind { Graphemes, Wordbreaks, Sentences, Linebreaks }

    /// <summary>The separator tokens that <see cref="TokenSplitEnumerable"/> splits on.</summary>
    internal enum TokenKind { Newlines, Whitespaces, Delimiters }

    /// <summary>Writes the byte lengths of the next segments of <paramref name="text"/> into the
    /// caller's <paramref name="lengths"/> and returns the count written. Allocation-free. Segments
    /// tile the text, each starting where the previous one ended, so resume at the sum of the
    /// lengths; only an empty text yields 0.</summary>
    /// <remarks>Graphemes ≈ <see cref="System.Globalization.StringInfo"/> /
    /// <see cref="System.Globalization.TextElementEnumerator"/>; words/sentences/lines follow
    /// UAX-29 / UAX-14. SIMD-accelerated, deterministic, over UTF-8 bytes (no locale, no transcode).
    /// Keywords: grapheme, word break, sentence, line break, TextElement, BreakIterator.</remarks>
    /// <example>Segmentation tiles the text — every byte lands in exactly one segment. By
    /// <see cref="SegmentKind.Graphemes"/>, the flag 🇺🇸 is one cluster spanning two codepoints and "e"+U+0301
    /// (a decomposed é) is one cluster spanning two; by <see cref="SegmentKind.Wordbreaks"/>, "Hello, 世界" splits
    /// the Latin run from the CJK run.</example>
    public static int Segment(ReadOnlySpan<byte> text, SegmentKind kind, Span<long> lengths) {
        fixed (byte* t = text)
        fixed (long* l = lengths) {
            nint p = (nint)t, ls = (nint)l;
            nuint n = (nuint)text.Length, cap = (nuint)lengths.Length, count;
            ulong caps = CPUs;
            (string function, int status) = kind switch {
                SegmentKind.Graphemes => ("sz_utf8_graphemes_best",
                    Native.sz_utf8_graphemes_best(p, n, ls, cap, &count, caps, nint.Zero)),
                SegmentKind.Wordbreaks => ("sz_utf8_wordbreaks_best",
                    Native.sz_utf8_wordbreaks_best(p, n, ls, cap, &count, caps, nint.Zero)),
                SegmentKind.Sentences => ("sz_utf8_sentences_best",
                    Native.sz_utf8_sentences_best(p, n, ls, cap, &count, caps, nint.Zero)),
                SegmentKind.Linebreaks => ("sz_utf8_linebreaks_best",
                    Native.sz_utf8_linebreaks_best(p, n, ls, cap, &count, caps, nint.Zero)),
                _ => throw new ArgumentOutOfRangeException(nameof(kind)),
            };
            Check(function, status);
            return (int)count;
        }
    }

    /// <summary>Writes the (offset, length) of the next separator tokens of <paramref name="text"/>
    /// and returns the count. Only a full batch leaves text unscanned, and the scan resumes right
    /// after its last token.</summary>
    internal static int Tokenize(ReadOnlySpan<byte> text, TokenKind kind, Span<long> offsets, Span<long> lengths) {
        fixed (byte* t = text)
        fixed (long* o = offsets)
        fixed (long* l = lengths) {
            nint p = (nint)t, os = (nint)o, ls = (nint)l;
            nuint n = (nuint)text.Length, cap = (nuint)offsets.Length, count, consumed;
            ulong caps = CPUs;
            (string function, int status) = kind switch {
                TokenKind.Newlines => ("sz_utf8_newlines_best",
                    Native.sz_utf8_newlines_best(p, n, os, ls, cap, &count, &consumed, caps, nint.Zero)),
                TokenKind.Whitespaces => ("sz_utf8_whitespaces_best",
                    Native.sz_utf8_whitespaces_best(p, n, os, ls, cap, &count, &consumed, caps, nint.Zero)),
                TokenKind.Delimiters => ("sz_utf8_delimiters_best",
                    Native.sz_utf8_delimiters_best(p, n, os, ls, cap, &count, &consumed, caps, nint.Zero)),
                _ => throw new ArgumentOutOfRangeException(nameof(kind)),
            };
            Check(function, status);
            return (int)count;
        }
    }

    #endregion

    #region UTF-8 Case Folding and Uncased Matching

    /// <summary>Folds into the caller's <paramref name="destination"/> (must hold ≥ text.Length*3
    /// bytes) and returns the bytes written. Allocation-free.</summary>
    public static int UTF8UncasedFold(ReadOnlySpan<byte> text, Span<byte> destination) {
        if (text.Length == 0) return 0;
        if (destination.Length < (long)text.Length * 3)
            throw new ArgumentException("destination must hold at least text.Length*3 bytes", nameof(destination));
        nuint written;
        fixed (byte* s = text)
        fixed (byte* d = destination)
            Check("sz_utf8_uncased_fold_best", Native.sz_utf8_uncased_fold_best(
                (nint)s, (nuint)text.Length, (nint)d, &written, CPUs, nint.Zero));
        return (int)written;
    }

    /// <summary>Full Unicode case folding (UAX #21, one-to-many, e.g. ß → "ss"). Returns folded UTF-8.</summary>
    /// <remarks>Fills a gap: .NET has no public case-folding API (only culture-sensitive
    /// ToLower/ToUpper). Use for caseless matching/indexing. Keywords: case fold, caseless, casefold.</remarks>
    public static byte[] UTF8UncasedFold(ReadOnlySpan<byte> text) {
        if (text.Length == 0) return Array.Empty<byte>();
        byte[] rent = ArrayPool<byte>.Shared.Rent(checked(text.Length * 3)); // worst-case 3x expansion
        try {
            fixed (byte* s = text)
            fixed (byte* d = rent) {
                nuint n;
                Check("sz_utf8_uncased_fold_best", Native.sz_utf8_uncased_fold_best(
                    (nint)s, (nuint)text.Length, (nint)d, &n, CPUs, nint.Zero));
                return rent.AsSpan(0, (int)n).ToArray();
            }
        }
        finally { ArrayPool<byte>.Shared.Return(rent); }
    }

    /// <summary>Case-insensitive (full-fold) search: byte offset of the first match, or -1; sets
    /// <paramref name="matchLength"/> (may differ from needle length due to folding).</summary>
    /// <remarks>Fills a gap: no .NET caseless UTF-8 substring search. For repeated searches with the
    /// same needle, prefer <see cref="UTF8UncasedNeedle"/>.</remarks>
    public static long UTF8UncasedSearch(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle, out long matchLength) {
        fixed (byte* n = needle) {
            SzUTF8UncasedNeedle prepared;
            Check("sz_utf8_uncased_needle_init_best", Native.sz_utf8_uncased_needle_init_best(
                (nint)n, (nuint)needle.Length, &prepared, CPUs, nint.Zero));
            return UTF8UncasedSearch(haystack, &prepared, out matchLength);
        }
    }

    /// <summary>First byte offset of the <paramref name="needle"/> prepared from pinned bytes in
    /// <paramref name="haystack"/>, or -1, with the matched length.</summary>
    internal static long UTF8UncasedSearch(
        ReadOnlySpan<byte> haystack, SzUTF8UncasedNeedle* needle, out long matchLength) {
        byte empty = 0; // an empty span pins to null, which would read back as "no match"
        fixed (byte* pinned = haystack) {
            byte* h = haystack.IsEmpty ? &empty : pinned;
            nuint length;
            nint match;
            Check("sz_utf8_uncased_search_best", Native.sz_utf8_uncased_search_best(
                (nint)h, (nuint)haystack.Length, needle, &match, &length, CPUs, nint.Zero));
            matchLength = (long)length;
            return match == 0 ? -1 : (long)((byte*)match - h);
        }
    }

    /// <summary>Case-insensitive (full-fold) lexicographic comparison: -1, 0, or 1.</summary>
    /// <remarks>Fills a gap: no .NET Unicode case-folded ordinal comparison.</remarks>
    public static int UTF8UncasedOrder(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b) {
        int ordering;
        fixed (byte* pa = a)
        fixed (byte* pb = b)
            Check("sz_utf8_uncased_order_best", Native.sz_utf8_uncased_order_best(
                (nint)pa, (nuint)a.Length, (nint)pb, (nuint)b.Length, &ordering, CPUs, nint.Zero));
        return ordering;
    }

    #endregion

    #region Hashing Extras

    /// <summary>Hashes <paramref name="data"/> under each seed, writing results into
    /// <paramref name="hashes"/> (must hold ≥ seeds.Length entries). Allocation-free.</summary>
    public static void HashMultiseed(ReadOnlySpan<byte> data, ReadOnlySpan<ulong> seeds, Span<ulong> hashes) {
        if (hashes.Length < seeds.Length)
            throw new ArgumentException("hashes must hold at least seeds.Length entries", nameof(hashes));
        fixed (byte* p = data)
        fixed (ulong* s = seeds)
        fixed (ulong* o = hashes)
            Check("sz_hash_multiseed_best", Native.sz_hash_multiseed_best(
                (nint)p, (nuint)data.Length, (nint)s, (nuint)seeds.Length, (nint)o, CPUs, nint.Zero));
    }

    /// <summary>Allocating convenience: returns a fresh array of one hash per seed.</summary>
    public static ulong[] HashMultiseed(ReadOnlySpan<byte> data, ReadOnlySpan<ulong> seeds) {
        var result = new ulong[seeds.Length];
        HashMultiseed(data, seeds, result);
        return result;
    }

    #endregion

    #region Memory

    /// <summary>Fills <paramref name="buffer"/> with deterministic pseudo-random bytes derived from
    /// <paramref name="nonce"/> (AES-CTR-style; reproducible for the same nonce).</summary>
    public static void FillRandom(Span<byte> buffer, ulong nonce) {
        fixed (byte* p = buffer)
            Check("sz_fill_random_best", Native.sz_fill_random_best((nint)p, (nuint)buffer.Length, nonce, CPUs, nint.Zero));
    }

    /// <summary>Byte-wise table transform: destination[i] = lut[source[i]]. <paramref name="lut"/>
    /// must be exactly 256 bytes.</summary>
    public static void StringsLookup(Span<byte> destination, ReadOnlySpan<byte> source, ReadOnlySpan<byte> lut) {
        if (lut.Length != 256) throw new ArgumentException("LUT must be 256 bytes", nameof(lut));
        if (destination.Length < source.Length) throw new ArgumentException("destination too small", nameof(destination));
        if (source.IsEmpty) return;
        // One-string tapes over both buffers, whose equal sizes always fit; in place they share offsets.
        uint* offsets = stackalloc uint[4] { 0, (uint)source.Length, 0, (uint)source.Length };
        fixed (byte* d = destination)
        fixed (byte* s = source)
        fixed (byte* l = lut) {
            SzStringsView strings = SzStringsView.U32Tape(s, offsets, 1);
            SzStringsSpan tape = new() {
                Layout = 0, Count = 1, PayloadBytes = (nuint)source.Length, Data = d, Offsets = d == s ? offsets : offsets + 2 };
            Check("sz_strings_lookup_best", Native.sz_strings_lookup_best(
                &strings, null, 1, l, &tape, nint.Zero, 0, CPUs, nint.Zero));
        }
    }

    #endregion

    #region UTF-8 Normalization

    /// <summary>Unicode normalization forms, <see cref="NFKCCasefold"/> being NFKC with full case folding and
    /// without default-ignorable codepoints, the Unicode toNFKC_Casefold that caseless keys match on.</summary>
    public enum NormalForm { NFD = 0, NFC = 1, NFKD = 2, NFKC = 3, NFKCCasefold = 4 }

    private static int Growth(NormalForm form) => form is NormalForm.NFD or NormalForm.NFC ? 3 : 11;

    /// <summary>Normalizes into the caller's <paramref name="destination"/> (must hold ≥ text.Length*3
    /// bytes for NFD and NFC, text.Length*11 for the others) and returns the bytes written.
    /// Allocation-free.</summary>
    public static int UTF8Normalize(ReadOnlySpan<byte> text, NormalForm form, Span<byte> destination) {
        if (text.Length == 0) return 0;
        if (destination.Length < (long)text.Length * Growth(form))
            throw new ArgumentException($"destination must hold at least text.Length*{Growth(form)} bytes",
                nameof(destination));
        nuint written;
        fixed (byte* s = text)
        fixed (byte* d = destination)
            Check("sz_utf8_normalize_best", Native.sz_utf8_normalize_best(
                (nint)s, (nuint)text.Length, (int)form, (nint)d, &written, CPUs, nint.Zero));
        return (int)written;
    }

    /// <summary>Normalizes UTF-8 <paramref name="text"/> to the given form. Returns normalized UTF-8.</summary>
    /// <remarks>Equivalent to <see cref="string.Normalize(System.Text.NormalizationForm)"/>, but over
    /// UTF-8 bytes with no UTF-16 transcode.</remarks>
    /// <example>Composes "e"+U+0301 into a precomposed "é" under <see cref="NormalForm.NFC"/> (and back under
    /// <see cref="NormalForm.NFD"/>); expands the ligature "ﬁ" into "fi" under <see cref="NormalForm.NFKC"/>.</example>
    public static byte[] UTF8Normalize(ReadOnlySpan<byte> text, NormalForm form) {
        if (text.Length == 0) return Array.Empty<byte>();
        byte[] rent = ArrayPool<byte>.Shared.Rent(checked(text.Length * Growth(form)));
        try {
            fixed (byte* s = text)
            fixed (byte* d = rent) {
                nuint n;
                Check("sz_utf8_normalize_best", Native.sz_utf8_normalize_best(
                    (nint)s, (nuint)text.Length, (int)form, (nint)d, &n, CPUs, nint.Zero));
                return rent.AsSpan(0, (int)n).ToArray();
            }
        }
        finally { ArrayPool<byte>.Shared.Return(rent); }
    }

    /// <summary>Byte offset of the first violation of the given normalization form in
    /// <paramref name="text"/>, or -1 if it is already normalized.</summary>
    public static long UTF8FindDenormalized(ReadOnlySpan<byte> text, NormalForm form) {
        fixed (byte* s = text) {
            nint violation;
            Check("sz_utf8_find_denormalized_best", Native.sz_utf8_find_denormalized_best(
                (nint)s, (nuint)text.Length, (int)form, &violation, CPUs, nint.Zero));
            return violation == 0 ? -1 : (long)((byte*)violation - s);
        }
    }

    #endregion

    #region Collections

    /// <summary>Writes the sorting permutation of <paramref name="items"/> into <paramref name="order"/>
    /// (must hold ≥ items.Count entries) and returns the count of sorted indices
    /// (<paramref name="top"/> if &gt; 0, else items.Count). Allocation-free for the result.</summary>
    /// <remarks>Like <see cref="System.Array.Sort(System.Array)"/> with
    /// <see cref="System.StringComparer.Ordinal"/>, but returns indices and runs over UTF-8 bytes.</remarks>
    public static int SortOrder(IReadOnlyList<byte[]> items, Span<long> order, bool reverse = false, long top = 0, bool uncased = false) {
        int n = items.Count;
        if (n == 0) return 0;
        if (order.Length < n) throw new ArgumentException($"order must hold at least {n} entries", nameof(order));
        ulong* offsets = (ulong*)NativeMemory.Alloc((nuint)n + 1, sizeof(ulong));
        byte* data = null;
        try {
            data = FillTape(items, offsets);
            SzStringsView strings = SzStringsView.U64Tape(data, offsets, (nuint)n);
            fixed (long* ord = order)
                SortOrderStrings(&strings, ord, top, reverse, uncased);
            return top > 0 ? (int)Math.Min(top, n) : n;
        }
        finally {
            NativeMemory.Free(data); NativeMemory.Free(offsets);
        }
    }

    /// <summary>Allocating convenience: returns a fresh permutation array.</summary>
    public static long[] SortOrder(IReadOnlyList<byte[]> items, bool reverse = false, long top = 0, bool uncased = false) {
        int n = items.Count;
        if (n == 0) return Array.Empty<long>();
        var order = new long[n];
        int count = SortOrder(items, order, reverse, top, uncased);
        return count == n ? order : order.AsSpan(0, count).ToArray();
    }

    /// <summary>Sorts the segments of a single buffer in place — given per-segment <paramref name="starts"/>
    /// and <paramref name="lengths"/> (as produced by the split iterators), writes their sorting permutation
    /// into <paramref name="order"/> and returns the count. Zero-copy: no segment bytes are materialised.</summary>
    /// <remarks>Sort the lines of a file without building a <c>byte[][]</c>: collect ranges from a
    /// <see cref="SplitEnumerator"/>, then sort them here.</remarks>
    public static int SortOrder(
        ReadOnlySpan<byte> text,
        ReadOnlySpan<long> starts,
        ReadOnlySpan<long> lengths,
        Span<long> order,
        bool reverse = false,
        long top = 0,
        bool uncased = false) {
        int n = starts.Length;
        if (n == 0) return 0;
        if (lengths.Length < n) throw new ArgumentException($"lengths must hold at least {n} entries", nameof(lengths));
        if (order.Length < n) throw new ArgumentException($"order must hold at least {n} entries", nameof(order));
        for (int i = 0; i < n; i++)
            if (starts[i] < 0 || lengths[i] < 0 || starts[i] > text.Length - lengths[i])
                throw new ArgumentOutOfRangeException(nameof(starts), $"segment {i} falls outside the text");
        fixed (byte* basePtr = text)
        fixed (long* segmentStarts = starts)
        fixed (long* segmentLengths = lengths)
        fixed (long* ord = order) {
            SegmentRanges ranges;
            ranges.Base = basePtr;
            ranges.Starts = segmentStarts;
            ranges.Lengths = segmentLengths;
            SzStringsView strings = SzStringsView.Accessor(&SegmentRanges.Get, &ranges, (nuint)n);
            SortOrderStrings(&strings, ord, top, reverse, uncased);
        }
        return top > 0 ? (int)Math.Min(top, n) : n;
    }

    private static void SortOrderStrings(SzStringsView* strings, long* order, long top, bool reverse, bool uncased) {
        if (uncased)
            Check("sz_sort_uncased_order_best", Native.sz_sort_uncased_order_best(
                strings, (nuint)top, reverse ? 1 : 0, order, nint.Zero, CPUs, nint.Zero));
        else
            Check("sz_sort_order_best", Native.sz_sort_order_best(
                strings, (nuint)top, reverse ? 1 : 0, order, nint.Zero, CPUs, nint.Zero));
    }

    /// <summary>Inner-joins two de-duplicated sequences, writing matching index pairs into
    /// <paramref name="firstPositions"/> / <paramref name="secondPositions"/> (each must hold ≥
    /// min(a.Count, b.Count) entries) and returns the match count. Allocation-free for the result.</summary>
    public static int Intersect(IReadOnlyList<byte[]> a, IReadOnlyList<byte[]> b, Span<long> firstPositions, Span<long> secondPositions, ulong seed = 0) {
        int na = a.Count, nb = b.Count;
        if (na == 0 || nb == 0) return 0;
        int minN = Math.Min(na, nb);
        if (firstPositions.Length < minN || secondPositions.Length < minN)
            throw new ArgumentException($"position spans must hold at least {minN} entries");
        ulong* offsetsA = (ulong*)NativeMemory.Alloc((nuint)na + 1, sizeof(ulong));
        ulong* offsetsB = (ulong*)NativeMemory.Alloc((nuint)nb + 1, sizeof(ulong));
        byte* dataA = null, dataB = null;
        try {
            dataA = FillTape(a, offsetsA);
            dataB = FillTape(b, offsetsB);
            SzStringsView stringsA = SzStringsView.U64Tape(dataA, offsetsA, (nuint)na);
            SzStringsView stringsB = SzStringsView.U64Tape(dataB, offsetsB, (nuint)nb);
            nuint size;
            fixed (long* fp = firstPositions)
            fixed (long* sp = secondPositions)
                Check("sz_intersect_best", Native.sz_intersect_best(
                    &stringsA, &stringsB, seed, &size, fp, sp, nint.Zero, CPUs, nint.Zero));
            return (int)size;
        }
        finally {
            NativeMemory.Free(dataA); NativeMemory.Free(offsetsA);
            NativeMemory.Free(dataB); NativeMemory.Free(offsetsB);
        }
    }

    /// <summary>Gathers <paramref name="items"/> into a tape: returns their bytes back to back, which the caller
    /// frees, and fills <paramref name="offsets"/>, one per item and one past the last.</summary>
    private static byte* FillTape(IReadOnlyList<byte[]> items, ulong* offsets) {
        ulong total = 0;
        offsets[0] = 0;
        for (int i = 0; i < items.Count; i++) offsets[i + 1] = total += (ulong)items[i].Length;
        byte* data = (byte*)NativeMemory.Alloc((nuint)Math.Max(total, 1));
        for (int i = 0; i < items.Count; i++) items[i].CopyTo(new Span<byte>(data + offsets[i], items[i].Length));
        return data;
    }

    #endregion

    #region Iteration

    /// <summary>Lazily enumerates the Unicode codepoints of <paramref name="text"/> as
    /// <see cref="System.Text.Rune"/>s (ill-formed sequences yield U+FFFD).</summary>
    /// <remarks>Like <see cref="string.EnumerateRunes"/>, over UTF-8 bytes; batches 64 per native call.
    /// Allocation-free; synchronous <c>foreach</c> only (the enumerator is a ref struct).</remarks>
    public static RuneEnumerable UTF8Runes(ReadOnlySpan<byte> text) => new(text);

    /// <summary>Lazily enumerates UAX-29 word segments as byte-slice views (tiling; no empty segments).</summary>
    /// <remarks>Like iterating <see cref="System.Globalization.StringInfo"/> word elements, but over UTF-8 bytes.</remarks>
    public static SegmentEnumerable UTF8Wordbreaks(ReadOnlySpan<byte> text) => new(text, SegmentKind.Wordbreaks);

    /// <summary>Lazily enumerates UAX-29 grapheme clusters as byte-slice views (tiling).</summary>
    /// <remarks>Like <see cref="System.Globalization.StringInfo.GetTextElementEnumerator(string)"/>, over UTF-8 bytes.</remarks>
    public static SegmentEnumerable UTF8Graphemes(ReadOnlySpan<byte> text) => new(text, SegmentKind.Graphemes);

    /// <summary>Lazily enumerates UAX-29 sentences as byte-slice views (tiling).</summary>
    public static SegmentEnumerable UTF8Sentences(ReadOnlySpan<byte> text) => new(text, SegmentKind.Sentences);

    /// <summary>Lazily enumerates UAX-14 line-break units as byte-slice views (tiling).</summary>
    public static SegmentEnumerable UTF8Linebreaks(ReadOnlySpan<byte> text) => new(text, SegmentKind.Linebreaks);

    #endregion

    #region Splitting

    /// <summary>Lazily splits <paramref name="text"/> on each occurrence of <paramref name="separator"/>,
    /// yielding the segments between separators as byte-slice views. Empty segments are kept by default
    /// (like <see cref="string.Split(string[],System.StringSplitOptions)"/>); chain <c>.SkipEmpty()</c>,
    /// <c>.KeepSeparator()</c>, or <c>.WithMaxSplit(n)</c> to change behaviour.</summary>
    public static SplitEnumerable Split(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator) =>
        SplitEnumerable.Substring(text, separator, reverse: false);

    /// <summary>As <see cref="Split"/> but scanning from the end; yields the last segment first.</summary>
    public static SplitEnumerable RSplit(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator) =>
        SplitEnumerable.Substring(text, separator, reverse: true);

    /// <summary>Lazily splits on any byte in <paramref name="separators"/> (like splitting on a character set).</summary>
    public static SplitEnumerable SplitByteset(ReadOnlySpan<byte> text, Byteset separators) =>
        SplitEnumerable.OfByteset(text, separators, reverse: false);

    /// <summary>As <see cref="SplitByteset"/> but scanning from the end.</summary>
    public static SplitEnumerable RSplitByteset(ReadOnlySpan<byte> text, Byteset separators) =>
        SplitEnumerable.OfByteset(text, separators, reverse: true);

    /// <summary>Lazily enumerates the byte offsets of every (non-overlapping) match of
    /// <paramref name="needle"/> in <paramref name="haystack"/>; chain <c>.Overlapping()</c> for overlaps.
    /// Counting the result is the occurrence count. An empty needle matches at every offset, the
    /// end included.</summary>
    public static MatchEnumerable Matches(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle) =>
        new(haystack, needle, stride: Math.Max(needle.Length, 1));

    /// <summary>Lazily splits on Unicode newline runs, yielding the lines between them. Chain
    /// <c>.WithSeparators()</c> for a lossless interleave or <c>.SkipEmpty()</c> to drop blanks.</summary>
    public static TokenSplitEnumerable UTF8SplitNewlines(ReadOnlySpan<byte> text) =>
        new(text, TokenKind.Newlines, SplitParts.Between, skipEmpty: false);

    /// <summary>Lazily splits on Unicode whitespace runs, yielding the fields between them.</summary>
    public static TokenSplitEnumerable UTF8SplitWhitespaces(ReadOnlySpan<byte> text) =>
        new(text, TokenKind.Whitespaces, SplitParts.Between, skipEmpty: false);

    /// <summary>Lazily splits on Unicode delimiter runs (punctuation/symbols/separators).</summary>
    public static TokenSplitEnumerable UTF8SplitDelimiters(ReadOnlySpan<byte> text) =>
        new(text, TokenKind.Delimiters, SplitParts.Between, skipEmpty: false);

    /// <summary>Lazily enumerates case-insensitive (full-fold) matches of <paramref name="needle"/>,
    /// yielding each match's offset and matched length (which may differ from the needle length due to
    /// folding, e.g. "ß" matching "SS"). Chain <c>.Overlapping()</c> for overlapping matches. An
    /// empty needle matches at every codepoint boundary, the end included.</summary>
    public static UTF8UncasedMatchEnumerable UTF8UncasedMatches(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle) =>
        new(haystack, needle, overlapping: false);

    /// <summary>Splits at the first occurrence of <paramref name="separator"/> into (before, separator,
    /// after) views; if absent, returns (<paramref name="text"/>, empty, empty).</summary>
    public static Partition Partition(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator) {
        long at = Find(text, separator);
        if (at < 0) return new Partition(text, default, default);
        return new Partition(text.Slice(0, (int)at), text.Slice((int)at, separator.Length), text.Slice((int)at + separator.Length));
    }

    /// <summary>As <see cref="Partition"/> but at the last occurrence; if absent, returns
    /// (empty, empty, <paramref name="text"/>).</summary>
    public static Partition RPartition(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator) {
        long at = RFind(text, separator);
        if (at < 0) return new Partition(default, default, text);
        return new Partition(text.Slice(0, (int)at), text.Slice((int)at, separator.Length), text.Slice((int)at + separator.Length));
    }

    #endregion

    #region Capabilities and Library Metadata

    /// <summary>Every CPU capability, <c>sz_cap_cpus_k</c>, which every call passes and the library clamps to
    /// what this CPU runs.</summary>
    internal const ulong CPUs = (1UL << 48) - 1;

    /// <summary>Names the capabilities in <paramref name="capabilities"/>, comma-separated, like "serial,haswell".</summary>
    public static string CapabilitiesName(ulong capabilities) {
        const int capacity = 256; // `STRINGZILLA_CAPABILITIES_NAME_CAPACITY`
        byte* names = stackalloc byte[capacity];
        nuint written = Native.sz_capabilities_name(capabilities, names, capacity);
        return Marshal.PtrToStringUTF8((nint)names, (int)written);
    }

    /// <summary>Version of the native StringZilla library this binding is running
    /// against.</summary>
    public static Version Version =>
        new(Native.sz_version_major(), Native.sz_version_minor(), Native.sz_version_patch());

    /// <summary>Throws a <see cref="StatusException"/> naming <paramref name="function"/> unless <paramref name="status"/> succeeded.</summary>
    internal static void Check(string function, int status) {
        if (status != 0) throw StatusException.Of(function, status);
    }

    #endregion
}

/// <summary>Which runtime a device belongs to, as the <c>sz_&lt;kind&gt;_*</c> C functions name it.</summary>
public enum DeviceKind { CPU, CUDA, ROCm, Metal }

/// <summary>One device StringZilla can run kernels on: the host CPU, or a GPU by its runtime's own ordinal,
/// the one <c>cudaSetDevice</c> or <c>hipSetDevice</c> takes, or the position in Metal's device list.</summary>
/// <remarks>Prefer <see cref="CapabilitiesEnabled"/> unless you specifically mean one of the raw axes:
/// <see cref="CapabilitiesDetected"/> describes the device and says nothing about whether a kernel was compiled
/// into this binary, so selecting on it alone claims support for code that may not exist. Every call of this
/// binding dispatches over the CPU's enabled set; a GPU device only reports its masks here.</remarks>
public readonly unsafe record struct Device {
    private const int MissingGPU = -16; // `sz_missing_gpu_k`

    /// <summary>The runtime this device belongs to.</summary>
    public DeviceKind Kind { get; }

    /// <summary>The runtime's own index of this device, below <see cref="CountDevices"/>.</summary>
    public ulong Ordinal { get; }

    /// <summary>Device <paramref name="ordinal"/> of <paramref name="kind"/>.</summary>
    /// <exception cref="StatusException">Without a device of <paramref name="kind"/>, or past the last one.</exception>
    public Device(DeviceKind kind, ulong ordinal = 0) {
        if (ordinal >= CountDevices(kind)) throw new StatusException($"Device({kind}, {ordinal})", MissingGPU);
        Kind = kind;
        Ordinal = ordinal;
    }

    /// <summary>The host CPU, which every build has.</summary>
    public static Device CPU => default;

    /// <summary>How many devices of <paramref name="kind"/> the process sees: one CPU, or the GPUs its runtime counts,
    /// zero without one.</summary>
    /// <exception cref="StatusException">When the runtime can't be queried.</exception>
    public static ulong CountDevices(DeviceKind kind) {
        nuint count = 1;
        (string function, int status) = kind switch {
            DeviceKind.CPU => ("", 0),
            DeviceKind.CUDA => ("sz_count_devices_cuda", Native.sz_count_devices_cuda(&count)),
            DeviceKind.ROCm => ("sz_count_devices_rocm", Native.sz_count_devices_rocm(&count)),
            DeviceKind.Metal => ("sz_count_devices_metal", Native.sz_count_devices_metal(&count)),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        if (status == MissingGPU) return 0;
        Sz.Check(function, status);
        return count;
    }

    /// <summary>What this device runs, whether or not this binary holds kernels for it.</summary>
    /// <exception cref="StatusException">When the runtime can't be queried.</exception>
    public ulong CapabilitiesDetected {
        get {
            ulong mask = 0;
            nuint device = (nuint)Ordinal;
            switch (Kind) {
                case DeviceKind.CPU: Sz.Check("sz_capabilities_detected_cpu", Native.sz_capabilities_detected_cpu(&mask)); break;
                case DeviceKind.CUDA: Sz.Check("sz_capabilities_detected_cuda", Native.sz_capabilities_detected_cuda(device, &mask)); break;
                case DeviceKind.ROCm: Sz.Check("sz_capabilities_detected_rocm", Native.sz_capabilities_detected_rocm(device, &mask)); break;
                case DeviceKind.Metal: Sz.Check("sz_capabilities_detected_metal", Native.sz_capabilities_detected_metal(device, &mask)); break;
            }
            return mask;
        }
    }

    /// <summary>What this binary holds kernels for that this device runs, whether or not it offers them.</summary>
    /// <exception cref="StatusException">When the runtime can't be queried.</exception>
    public ulong CapabilitiesCompiled {
        get {
            ulong mask = 0;
            nuint device = (nuint)Ordinal;
            switch (Kind) {
                case DeviceKind.CPU: Sz.Check("sz_capabilities_compiled_cpu", Native.sz_capabilities_compiled_cpu(&mask)); break;
                case DeviceKind.CUDA: Sz.Check("sz_capabilities_compiled_cuda", Native.sz_capabilities_compiled_cuda(device, &mask)); break;
                case DeviceKind.ROCm: Sz.Check("sz_capabilities_compiled_rocm", Native.sz_capabilities_compiled_rocm(device, &mask)); break;
                case DeviceKind.Metal: Sz.Check("sz_capabilities_compiled_metal", Native.sz_capabilities_compiled_metal(device, &mask)); break;
            }
            return mask;
        }
    }

    /// <summary>What this device's calls run: <see cref="CapabilitiesDetected"/> and <see cref="CapabilitiesCompiled"/>
    /// at once. On the CPU it always contains the serial fallback, bit 0.</summary>
    /// <exception cref="StatusException">When the runtime can't be queried.</exception>
    public ulong CapabilitiesEnabled {
        get {
            ulong mask = 0;
            nuint device = (nuint)Ordinal;
            switch (Kind) {
                case DeviceKind.CPU: Sz.Check("sz_capabilities_enabled_cpu", Native.sz_capabilities_enabled_cpu(&mask)); break;
                case DeviceKind.CUDA: Sz.Check("sz_capabilities_enabled_cuda", Native.sz_capabilities_enabled_cuda(device, &mask)); break;
                case DeviceKind.ROCm: Sz.Check("sz_capabilities_enabled_rocm", Native.sz_capabilities_enabled_rocm(device, &mask)); break;
                case DeviceKind.Metal: Sz.Check("sz_capabilities_enabled_metal", Native.sz_capabilities_enabled_metal(device, &mask)); break;
            }
            return mask;
        }
    }

    /// <summary>Prepares the calling thread for the kernels of <paramref name="capabilities"/>, usually
    /// <see cref="CapabilitiesEnabled"/>; call it once on every thread that runs them.</summary>
    /// <exception cref="MissingKernelException">On a GPU, which has no thread state to configure.</exception>
    public void ConfigureThread(ulong capabilities) {
        if (Kind != DeviceKind.CPU) throw new MissingKernelException($"ConfigureThread on {this}");
        Sz.Check("sz_configure_thread_cpu", Native.sz_configure_thread_cpu(capabilities));
    }
}

/// <summary>Stack-only batch buffer of 64 longs for the segmentation/split enumerators.</summary>
[System.Runtime.CompilerServices.InlineArray(64)]
internal struct LongBuf64 {
    private long _element0;
}

/// <summary>Stack-only batch buffer of 64 Int32 codepoints for the rune enumerator.</summary>
[System.Runtime.CompilerServices.InlineArray(64)]
internal struct IntBuf64 {
    private int _element0;
}

/// <summary>Allocation-free <c>foreach</c> source over UTF-8 codepoints. See <see cref="Sz.UTF8Runes"/>.</summary>
public readonly ref struct RuneEnumerable {
    private readonly ReadOnlySpan<byte> _text;

    /// <summary>Creates a source over the UTF-8 codepoints of <paramref name="text"/>.</summary>
    public RuneEnumerable(ReadOnlySpan<byte> text) => _text = text;

    /// <summary>Returns an enumerator over the codepoints.</summary>
    public RuneEnumerator GetEnumerator() => new(_text);
}

/// <summary>Ref-struct enumerator yielding <see cref="Rune"/>s, batched 64 per native call.</summary>
public ref struct RuneEnumerator {
    private ReadOnlySpan<byte> _rest;
    private IntBuf64 _runes;
    private int _count;
    private int _index;

    internal RuneEnumerator(ReadOnlySpan<byte> text) => _rest = text;

    /// <summary>The codepoint at the current position.</summary>
    public Rune Current { get; private set; }

    /// <summary>Advances to the next codepoint, decoding another batch when the current one is used
    /// up.</summary>
    public bool MoveNext() {
        if (_index == _count) {
            if (_rest.IsEmpty) return false;
            _count = Sz.UTF8Decode(_rest, _runes[..], out long consumed);
            _rest = _rest[(int)consumed..];
            _index = 0;
        }
        Current = new Rune(_runes[_index++]);
        return true;
    }
}

/// <summary>Allocation-free <c>foreach</c> source over UTF-8 segments. See <see cref="Sz.UTF8Wordbreaks"/>.</summary>
public readonly ref struct SegmentEnumerable {
    private readonly ReadOnlySpan<byte> _text;
    private readonly Sz.SegmentKind _kind;

    /// <summary>Creates a source over the segments of <paramref name="text"/> of the given
    /// <paramref name="kind"/>.</summary>
    public SegmentEnumerable(ReadOnlySpan<byte> text, Sz.SegmentKind kind) {
        _text = text;
        _kind = kind;
    }

    /// <summary>Returns an enumerator over the segments.</summary>
    public SegmentEnumerator GetEnumerator() => new(_text, _kind);
}

/// <summary>Ref-struct enumerator yielding byte-slice views of segments, batched 64 per native call.</summary>
public ref struct SegmentEnumerator {
    private ReadOnlySpan<byte> _rest;
    private readonly Sz.SegmentKind _kind;
    private LongBuf64 _lengths;
    private int _count;
    private int _index;

    internal SegmentEnumerator(ReadOnlySpan<byte> text, Sz.SegmentKind kind) {
        _rest = text;
        _kind = kind;
    }

    /// <summary>The segment at the current position, as a view into the original text.</summary>
    public ReadOnlySpan<byte> Current { get; private set; }

    /// <summary>Advances to the next segment, asking the native library for another batch when
    /// needed.</summary>
    public bool MoveNext() {
        if (_index == _count) {
            if (_rest.IsEmpty) return false;
            _count = Sz.Segment(_rest, _kind, _lengths[..]);
            _index = 0;
        }
        int length = (int)_lengths[_index++];
        Current = _rest[..length];
        _rest = _rest[length..];
        return true;
    }
}

/// <summary>Allocation-free <c>foreach</c> source over split segments. See <see cref="Sz.Split"/>.</summary>
public readonly ref struct SplitEnumerable {
    private readonly ReadOnlySpan<byte> _text;
    private readonly ReadOnlySpan<byte> _separator;
    private readonly Byteset _byteset;
    private readonly bool _reverse;
    private readonly bool _keepSeparator;
    private readonly bool _skipEmpty;
    private readonly long _maxSplit;

    private SplitEnumerable(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator, Byteset byteset,
        bool reverse, bool keepSeparator, bool skipEmpty, long maxSplit) {
        _text = text;
        _separator = separator;
        _byteset = byteset;
        _reverse = reverse;
        _keepSeparator = keepSeparator;
        _skipEmpty = skipEmpty;
        _maxSplit = maxSplit;
    }

    internal static SplitEnumerable Substring(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator, bool reverse) =>
        new(text, separator, default, reverse, false, false, -1);

    internal static SplitEnumerable OfByteset(ReadOnlySpan<byte> text, Byteset set, bool reverse) =>
        new(text, default, set, reverse, false, false, -1);

    /// <summary>Drop zero-length segments.</summary>
    public SplitEnumerable SkipEmpty() =>
        new(_text, _separator, _byteset, _reverse, _keepSeparator, true, _maxSplit);

    /// <summary>Keep the separator attached to each segment: the trailing separator when splitting forward,
    /// the leading separator when splitting in reverse.</summary>
    public SplitEnumerable KeepSeparator() =>
        new(_text, _separator, _byteset, _reverse, true, _skipEmpty, _maxSplit);

    /// <summary>Stop after <paramref name="maxSplit"/> separators, leaving the rest as one final
    /// segment: 0 yields the whole text, and a negative count, the default, splits at every
    /// separator.</summary>
    public SplitEnumerable WithMaxSplit(long maxSplit) =>
        new(_text, _separator, _byteset, _reverse, _keepSeparator, _skipEmpty, maxSplit);

    /// <summary>Returns an enumerator over the split segments.</summary>
    public SplitEnumerator GetEnumerator() =>
        new(_text, _separator, _byteset, _reverse, _keepSeparator, _skipEmpty, _maxSplit);
}

/// <summary>Ref-struct enumerator yielding split segments as byte-slice views.</summary>
public ref struct SplitEnumerator {
    private readonly ReadOnlySpan<byte> _text;
    private readonly ReadOnlySpan<byte> _separator; // empty for a byte-set split, 1 byte per match
    private Byteset _byteset; // empty for a substring split, so an empty separator never matches
    private readonly bool _reverse;
    private readonly bool _keepSeparator;
    private readonly bool _skipEmpty;
    private long _splitsLeft; // negative for unlimited
    private int _start, _end; // the remaining text, with the start past the end once exhausted

    internal SplitEnumerator(ReadOnlySpan<byte> text, ReadOnlySpan<byte> separator, Byteset byteset,
        bool reverse, bool keepSeparator, bool skipEmpty, long maxSplit) {
        _text = text;
        _separator = separator;
        _byteset = byteset;
        _reverse = reverse;
        _keepSeparator = keepSeparator;
        _skipEmpty = skipEmpty;
        _splitsLeft = maxSplit;
        _end = text.Length;
    }

    /// <summary>The segment at the current position, as a view into the original text.</summary>
    public ReadOnlySpan<byte> Current { get; private set; }

    /// <summary>Advances to the next segment, honoring the skip-empty, keep-separator and maximum
    /// split settings.</summary>
    public bool MoveNext() {
        while (_start <= _end) {
            ReadOnlySpan<byte> rest = _text[_start.._end];
            long found = _splitsLeft == 0 ? -1 : Find(rest);
            if (found < 0) {
                Current = rest;
                _start = _end + 1;
            }
            else {
                int at = _start + (int)found, length = Math.Max(_separator.Length, 1);
                _splitsLeft--;
                if (_reverse) {
                    Current = _text[(_keepSeparator ? at : at + length).._end];
                    _end = at;
                }
                else {
                    Current = _text[_start..(_keepSeparator ? at + length : at)];
                    _start = at + length;
                }
            }
            if (!_skipEmpty || !Current.IsEmpty) return true;
        }
        return false;
    }

    private long Find(ReadOnlySpan<byte> rest) =>
        _separator.IsEmpty
            ? _reverse ? Sz.RFindByteset(rest, ref _byteset) : Sz.FindByteset(rest, ref _byteset)
            : _reverse ? Sz.RFind(rest, _separator) : Sz.Find(rest, _separator);

    /// <summary>Returns a copy of this enumerator, so it can be used directly in
    /// <c>foreach</c>.</summary>
    public SplitEnumerator GetEnumerator() => this;
}

/// <summary>Allocation-free <c>foreach</c> source over match offsets. See <see cref="Sz.Matches"/>.</summary>
public readonly ref struct MatchEnumerable {
    private readonly ReadOnlySpan<byte> _haystack;
    private readonly ReadOnlySpan<byte> _needle;
    private readonly int _stride;

    internal MatchEnumerable(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle, int stride) {
        _haystack = haystack;
        _needle = needle;
        _stride = stride;
    }

    /// <summary>Report overlapping matches (advance by one byte instead of the needle length).</summary>
    public MatchEnumerable Overlapping() => new(_haystack, _needle, 1);

    /// <summary>Returns an enumerator over the match offsets.</summary>
    public MatchEnumerator GetEnumerator() => new(_haystack, _needle, _stride);
}

/// <summary>Ref-struct enumerator yielding the byte offset of each match.</summary>
public ref struct MatchEnumerator {
    private readonly ReadOnlySpan<byte> _haystack;
    private readonly ReadOnlySpan<byte> _needle;
    private readonly int _stride;
    private long _cursor; // past the end once exhausted

    internal MatchEnumerator(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle, int stride) {
        _haystack = haystack;
        _needle = needle;
        _stride = stride;
    }

    /// <summary>The byte offset of the current match.</summary>
    public long Current { get; private set; }

    /// <summary>Advances to the next match, or returns false once the haystack has no
    /// more.</summary>
    public bool MoveNext() {
        if (_cursor > _haystack.Length) return false;
        long found = Sz.Find(_haystack[(int)_cursor..], _needle);
        if (found < 0) {
            _cursor = _haystack.Length + 1;
            return false;
        }
        Current = _cursor + found;
        _cursor = Current + _stride;
        return true;
    }

    /// <summary>Returns a copy of this enumerator, so it can be used directly in
    /// <c>foreach</c>.</summary>
    public MatchEnumerator GetEnumerator() => this;
}

/// <summary>Which spans a separator-token split yields: the gaps, the separator runs, or both (lossless).</summary>
public enum SplitParts {
    Between,
    Separators,
    Both,
}

/// <summary>Allocation-free <c>foreach</c> source over separator-token splits. See <see cref="Sz.UTF8SplitWhitespaces"/>.</summary>
public readonly ref struct TokenSplitEnumerable {
    private readonly ReadOnlySpan<byte> _text;
    private readonly Sz.TokenKind _kind;
    private readonly SplitParts _parts;
    private readonly bool _skipEmpty;

    internal TokenSplitEnumerable(ReadOnlySpan<byte> text, Sz.TokenKind kind, SplitParts parts, bool skipEmpty) {
        _text = text;
        _kind = kind;
        _parts = parts;
        _skipEmpty = skipEmpty;
    }

    /// <summary>Also yield the separator runs, interleaved with the gaps (lossless reconstruction).</summary>
    public TokenSplitEnumerable WithSeparators() => new(_text, _kind, SplitParts.Both, _skipEmpty);

    /// <summary>Yield only the separator runs.</summary>
    public TokenSplitEnumerable OnlySeparators() => new(_text, _kind, SplitParts.Separators, _skipEmpty);

    /// <summary>Drop zero-length segments.</summary>
    public TokenSplitEnumerable SkipEmpty() => new(_text, _kind, _parts, true);

    /// <summary>Returns an enumerator over the separator-token split spans.</summary>
    public TokenSplitEnumerator GetEnumerator() => new(_text, _kind, _parts, _skipEmpty);
}

/// <summary>Ref-struct enumerator yielding separator-token split spans, batched 64 separators per call.</summary>
public ref struct TokenSplitEnumerator {
    private ReadOnlySpan<byte> _rest; // from where the batch's scan began
    private readonly Sz.TokenKind _kind;
    private readonly SplitParts _parts;
    private readonly bool _skipEmpty;
    private LongBuf64 _offsets;
    private LongBuf64 _lengths;
    private int _count;
    private int _step; // 2k is the gap before token k, 2k + 1 the token; past 2 * _count once done

    internal TokenSplitEnumerator(ReadOnlySpan<byte> text, Sz.TokenKind kind, SplitParts parts, bool skipEmpty) {
        _rest = text;
        _kind = kind;
        _parts = parts;
        _skipEmpty = skipEmpty;
        _count = Sz.Tokenize(text, kind, _offsets[..], _lengths[..]);
    }

    /// <summary>The span at the current position, as a view into the original text.</summary>
    public ReadOnlySpan<byte> Current { get; private set; }

    /// <summary>Advances to the next span, tokenizing another batch of separators when
    /// needed.</summary>
    public bool MoveNext() {
        while (true) {
            if (_step == 2 * _count && _count == 64) {
                _rest = _rest[(int)(_offsets[_count - 1] + _lengths[_count - 1])..];
                _count = Sz.Tokenize(_rest, _kind, _offsets[..], _lengths[..]);
                _step = 0;
            }
            if (_step > 2 * _count) return false;
            int token = _step >> 1;
            bool isToken = (_step++ & 1) != 0;
            if (_parts == (isToken ? SplitParts.Between : SplitParts.Separators)) continue;
            int from = (int)(isToken ? _offsets[token] : token == 0 ? 0 : _offsets[token - 1] + _lengths[token - 1]);
            int to = isToken ? from + (int)_lengths[token] : token == _count ? _rest.Length : (int)_offsets[token];
            if (_skipEmpty && from == to) continue;
            Current = _rest[from..to];
            return true;
        }
    }

    /// <summary>Returns a copy of this enumerator, so it can be used directly in
    /// <c>foreach</c>.</summary>
    public TokenSplitEnumerator GetEnumerator() => this;
}

/// <summary>A single split point: the spans before, of, and after a separator. See <see cref="Sz.Partition"/>.</summary>
public readonly ref struct Partition {
    /// <summary>The span before the separator.</summary>
    public readonly ReadOnlySpan<byte> Before;
    /// <summary>The separator itself.</summary>
    public readonly ReadOnlySpan<byte> Separator;
    /// <summary>The span after the separator.</summary>
    public readonly ReadOnlySpan<byte> After;

    /// <summary>Creates a partition from the three given spans.</summary>
    public Partition(ReadOnlySpan<byte> before, ReadOnlySpan<byte> separator, ReadOnlySpan<byte> after) {
        Before = before;
        Separator = separator;
        After = after;
    }

    /// <summary>Assigns <see cref="Before"/>, <see cref="Separator"/> and <see cref="After"/> to
    /// the output parameters.</summary>
    public void Deconstruct(out ReadOnlySpan<byte> before, out ReadOnlySpan<byte> separator, out ReadOnlySpan<byte> after) {
        before = Before;
        separator = Separator;
        after = After;
    }
}

/// <summary>One case-insensitive match: its byte offset and matched length (folding may make the latter
/// differ from the needle length).</summary>
public readonly struct UTF8UncasedMatch {
    /// <summary>Byte offset of the match in the haystack.</summary>
    public readonly long Offset;
    /// <summary>Matched length in bytes, which may differ from the needle length.</summary>
    public readonly long Length;

    /// <summary>Creates a match from a byte offset and a matched length.</summary>
    public UTF8UncasedMatch(long offset, long length) {
        Offset = offset;
        Length = length;
    }
}

/// <summary>Allocation-free <c>foreach</c> source over uncased matches. See <see cref="Sz.UTF8UncasedMatches"/>.</summary>
public readonly ref struct UTF8UncasedMatchEnumerable {
    private readonly ReadOnlySpan<byte> _haystack;
    private readonly ReadOnlySpan<byte> _needle;
    private readonly bool _overlapping;

    internal UTF8UncasedMatchEnumerable(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle, bool overlapping) {
        _haystack = haystack;
        _needle = needle;
        _overlapping = overlapping;
    }

    /// <summary>Report overlapping matches (advance by one byte) instead of skipping past each match.</summary>
    public UTF8UncasedMatchEnumerable Overlapping() => new(_haystack, _needle, true);

    /// <summary>Returns an enumerator over the uncased matches.</summary>
    public UTF8UncasedMatchEnumerator GetEnumerator() => new(_haystack, _needle, _overlapping);
}

/// <summary>Ref-struct enumerator yielding the <see cref="UTF8UncasedMatch"/>es of a needle prepared
/// once.</summary>
public unsafe ref struct UTF8UncasedMatchEnumerator {
    private readonly ReadOnlySpan<byte> _haystack;
    private readonly ReadOnlySpan<byte> _needle;
    private readonly bool _overlapping;
    private SzUTF8UncasedNeedle _prepared;
    private long _cursor; // past the end once exhausted

    internal UTF8UncasedMatchEnumerator(ReadOnlySpan<byte> haystack, ReadOnlySpan<byte> needle, bool overlapping) {
        _haystack = haystack;
        _needle = needle;
        _overlapping = overlapping;
        fixed (byte* n = needle)
        fixed (SzUTF8UncasedNeedle* prepared = &_prepared)
            Sz.Check("sz_utf8_uncased_needle_init_best", Native.sz_utf8_uncased_needle_init_best(
                (nint)n, (nuint)needle.Length, prepared, Sz.CPUs, nint.Zero));
    }

    /// <summary>The current uncased match.</summary>
    public UTF8UncasedMatch Current { get; private set; }

    /// <summary>Advances to the next uncased match, or returns false once the haystack has no
    /// more.</summary>
    public bool MoveNext() {
        if (_cursor > _haystack.Length) return false;
        fixed (byte* needle = _needle)
        fixed (SzUTF8UncasedNeedle* prepared = &_prepared) {
            prepared->Start = (nint)needle; // the GC may have moved the needle since `prepare`
            long found = Sz.UTF8UncasedSearch(_haystack[(int)_cursor..], prepared, out long length);
            if (found < 0) {
                _cursor = _haystack.Length + 1;
                return false;
            }
            long offset = _cursor + found;
            Current = new UTF8UncasedMatch(offset, length);
            // Overlapping and empty matches step a codepoint, keeping to rune boundaries.
            _cursor = offset + (length != 0 && !_overlapping
                ? length
                : offset < _haystack.Length
                    ? Math.Min(UTF8LeadWidth(_haystack[(int)offset]), _haystack.Length - offset)
                    : 1);
            return true;
        }
    }

    private static int UTF8LeadWidth(byte lead) =>
        (lead & 0x80) == 0 ? 1 : (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 1;

    /// <summary>Returns a copy of this enumerator, so it can be used directly in
    /// <c>foreach</c>.</summary>
    public UTF8UncasedMatchEnumerator GetEnumerator() => this;
}

/// <summary>A native call returned a non-success <c>sz_status_t</c>, kept in <see cref="Status"/>.</summary>
public class StatusException : InvalidOperationException {
    private protected const int MissingKernel = -19; // `sz_missing_kernel_k`

    /// <summary>The raw <c>sz_status_t</c> code, e.g. -10 for <c>sz_bad_alloc_k</c>.</summary>
    public int Status { get; }

    /// <summary>The C enumerator name of <see cref="Status"/>, e.g. <c>"sz_bad_alloc_k"</c>.</summary>
    public string StatusName => NameOf(Status);

    internal StatusException(string function, int status)
        : base($"{function} failed with {NameOf(status)} ({status})") => Status = status;

    /// <summary>The exception a failed <paramref name="status"/> raises, its subclass where one exists.</summary>
    internal static StatusException Of(string function, int status) =>
        status == MissingKernel ? new MissingKernelException(function) : new StatusException(function, status);

    private static string NameOf(int status) =>
        status switch {
            -10 => "sz_bad_alloc_k",
            -12 => "sz_invalid_utf8_k",
            -13 => "sz_contains_duplicates_k",
            -14 => "sz_overflow_risk_k",
            -15 => "sz_unexpected_dimensions_k",
            -16 => "sz_missing_gpu_k",
            -17 => "sz_device_code_mismatch_k",
            -18 => "sz_device_memory_mismatch_k",
            -19 => "sz_missing_kernel_k",
            -20 => "sz_misaligned_k",
            -22 => "sz_missing_library_k",
            -23 => "sz_unsupported_k",
            -24 => "sz_authentication_failed_k",
            -25 => "sz_invalid_syntax_k",
            _ => "sz_status_unknown_k",
        };
}

/// <summary>No kernel serves the call under the capabilities it may use, the <c>sz_missing_kernel_k</c> status,
/// as on a GPU device or under a mask a build without multiversioning folded away.</summary>
public sealed class MissingKernelException : StatusException {
    internal MissingKernelException(string function) : base(function, MissingKernel) { }
}

/// <summary>A 256-bit set of byte values.</summary>
[StructLayout(LayoutKind.Sequential, Size = 32)]
public unsafe struct Byteset {
    private fixed ulong _w[4];

    /// <summary>Adds <paramref name="value"/> to the set.</summary>
    public void Add(byte value) => _w[value >> 6] |= 1UL << (value & 63);

    /// <summary>Adds every byte of <paramref name="values"/> to the set.</summary>
    public void Add(ReadOnlySpan<byte> values) {
        foreach (byte v in values) Add(v);
    }

    /// <summary>Returns true if <paramref name="value"/> is in the set.</summary>
    public bool Contains(byte value) => (_w[value >> 6] & (1UL << (value & 63))) != 0;

    /// <summary>Replaces the set with its complement, so members become non-members and the
    /// reverse.</summary>
    public void Invert() {
        _w[0] = ~_w[0]; _w[1] = ~_w[1]; _w[2] = ~_w[2]; _w[3] = ~_w[3];
    }

    /// <summary>Creates a set holding every byte of <paramref name="values"/>.</summary>
    public static Byteset FromBytes(ReadOnlySpan<byte> values) {
        Byteset s = default;
        s.Add(values);
        return s;
    }
}

/// <summary>Incremental (streaming) StringZilla hash. Dispose to free the native state.</summary>
public sealed unsafe class Hasher : IDisposable {
    // sz_hash_state_t is 216 bytes; over-allocate and 64-byte align for SIMD safety.
    // The finalizer frees it, so every method keeps `this` alive past its native call.
    private void* _state;

    /// <summary>Allocates and initializes the native hash state with the given <paramref
    /// name="seed"/>.</summary>
    public Hasher(ulong seed = 0) {
        _state = NativeMemory.AlignedAlloc(256, 64);
        Sz.Check("sz_hash_state_init_best", Native.sz_hash_state_init_best((nint)_state, seed, Sz.CPUs, nint.Zero));
    }

    /// <summary>Feeds <paramref name="data"/> into the hash. Throws <see
    /// cref="ObjectDisposedException"/> after disposal.</summary>
    public void Update(ReadOnlySpan<byte> data) {
        if (_state == null) throw new ObjectDisposedException(nameof(Hasher));
        fixed (byte* p = data)
            Sz.Check("sz_hash_state_update_best", Native.sz_hash_state_update_best(
                (nint)_state, (nint)p, (nuint)data.Length, Sz.CPUs, nint.Zero));
        GC.KeepAlive(this);
    }

    /// <summary>Finalize without mutating state (may be called repeatedly).</summary>
    public ulong Digest() {
        if (_state == null) throw new ObjectDisposedException(nameof(Hasher));
        ulong hash;
        Sz.Check("sz_hash_state_digest_best", Native.sz_hash_state_digest_best((nint)_state, &hash, Sz.CPUs, nint.Zero));
        GC.KeepAlive(this);
        return hash;
    }

    /// <summary>Frees the native hash state; calling it again does nothing.</summary>
    public void Dispose() {
        if (_state != null) { NativeMemory.AlignedFree(_state); _state = null; }
    }

    ~Hasher() => Dispose();
}

/// <summary>A case-folding search needle, prepared once to search many haystacks from any
/// thread.</summary>
/// <remarks>Fills a gap: no .NET caseless UTF-8 search. Dispose to free the native copy.</remarks>
public sealed unsafe class UTF8UncasedNeedle : IDisposable {
    private SzUTF8UncasedNeedle* _needle; // followed by the copy of the needle bytes it points into

    /// <summary>Copies <paramref name="needle"/> into native memory and prepares it for caseless
    /// search.</summary>
    public UTF8UncasedNeedle(ReadOnlySpan<byte> needle) {
        _needle = (SzUTF8UncasedNeedle*)NativeMemory.Alloc((nuint)(sizeof(SzUTF8UncasedNeedle) + needle.Length));
        byte* bytes = (byte*)(_needle + 1);
        needle.CopyTo(new Span<byte>(bytes, needle.Length));
        Sz.Check("sz_utf8_uncased_needle_init_best", Native.sz_utf8_uncased_needle_init_best(
            (nint)bytes, (nuint)needle.Length, _needle, Sz.CPUs, nint.Zero));
    }

    /// <summary>First byte offset of this needle in <paramref name="haystack"/> (caseless), or -1.</summary>
    public long SearchIn(ReadOnlySpan<byte> haystack, out long matchLength) {
        if (_needle == null) throw new ObjectDisposedException(nameof(UTF8UncasedNeedle));
        long offset = Sz.UTF8UncasedSearch(haystack, _needle, out matchLength);
        GC.KeepAlive(this);
        return offset;
    }

    /// <summary>Frees the native copy of the needle; calling it again does nothing.</summary>
    public void Dispose() {
        if (_needle != null) { NativeMemory.Free(_needle); _needle = null; }
    }

    ~UTF8UncasedNeedle() => Dispose();
}

/// <summary>Mirrors C <c>sz_utf8_uncased_needle_t</c>, whose analysis doesn't depend on where
/// <see cref="Start"/> points.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct SzUTF8UncasedNeedle {
    public nint Start;
    public nuint Length;
    public nuint OffsetInUnfolded;
    public nuint LengthInUnfolded;
    public nuint FoldedSliceLength;
    public nuint ProbeSecond;
    public nuint ProbeThird;
    public fixed byte FoldedSlice[16];
    public fixed byte RelevantLeads[16];
    public uint Script;
}

/// <summary>Incremental SHA-256. Dispose to free the native state.</summary>
/// <remarks>Equivalent to <see cref="System.Security.Cryptography.IncrementalHash"/> with SHA-256,
/// SIMD-accelerated. One-shot: <see cref="Hash"/>.</remarks>
public sealed unsafe class SHA256 : IDisposable {
    private void* _state; // sz_sha256_state_t is 112 bytes

    public SHA256() {
        _state = NativeMemory.AlignedAlloc(128, 64);
        Sz.Check("sz_sha256_state_init_best", Native.sz_sha256_state_init_best((nint)_state, Sz.CPUs, nint.Zero));
    }

    /// <summary>Feeds <paramref name="data"/> into the hash. Throws <see
    /// cref="ObjectDisposedException"/> after disposal.</summary>
    public void Update(ReadOnlySpan<byte> data) {
        if (_state == null) throw new ObjectDisposedException(nameof(SHA256));
        fixed (byte* p = data)
            Sz.Check("sz_sha256_state_update_best", Native.sz_sha256_state_update_best(
                (nint)_state, (nint)p, (nuint)data.Length, Sz.CPUs, nint.Zero));
        GC.KeepAlive(this);
    }

    /// <summary>Writes the 32-byte digest into <paramref name="destination"/> (must be ≥ 32 bytes;
    /// non-mutating, may be called repeatedly). Allocation-free.</summary>
    public void Digest(Span<byte> destination) {
        if (_state == null) throw new ObjectDisposedException(nameof(SHA256));
        if (destination.Length < 32) throw new ArgumentException("destination must hold at least 32 bytes", nameof(destination));
        fixed (byte* o = destination)
            Sz.Check("sz_sha256_state_digest_best", Native.sz_sha256_state_digest_best(
                (nint)_state, (nint)o, Sz.CPUs, nint.Zero));
        GC.KeepAlive(this);
    }

    /// <summary>Finalize into a fresh 32-byte digest (non-mutating; may be called repeatedly).</summary>
    public byte[] Digest() {
        var digest = new byte[32];
        Digest(digest);
        return digest;
    }

    /// <summary>One-shot SHA-256 of <paramref name="data"/> → 32-byte digest.</summary>
    /// <remarks>Equivalent to <see cref="System.Security.Cryptography.SHA256.HashData(System.ReadOnlySpan{byte})"/>.</remarks>
    public static byte[] Hash(ReadOnlySpan<byte> data) {
        using var h = new SHA256();
        h.Update(data);
        return h.Digest();
    }

    /// <summary>Frees the native hash state; calling it again does nothing.</summary>
    public void Dispose() {
        if (_state != null) { NativeMemory.AlignedFree(_state); _state = null; }
    }

    ~SHA256() => Dispose();
}

/// <summary>P/Invoke entry points and native-library resolution.</summary>
internal static unsafe partial class Native {
    private const string Lib = "stringzilla";

    static Native() => NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, Resolve);

    private static nint Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath) {
        if (name != Lib) return nint.Zero;
        string file = NativeFileName();
        string rid = Rid();
        foreach (string dir in CandidateDirs(rid)) {
            string full = Path.Combine(dir, file);
            if (File.Exists(full) && NativeLibrary.TryLoad(full, out nint handle)) return handle;
        }
        return NativeLibrary.TryLoad(file, assembly, searchPath, out nint fallback) ? fallback : nint.Zero;
    }

    private static IEnumerable<string> CandidateDirs(string rid) {
        string? env = Environment.GetEnvironmentVariable("STRINGZILLA_NATIVE_DIR");
        if (!string.IsNullOrEmpty(env)) yield return env;
        // AppContext.BaseDirectory is AOT/single-file safe (unlike Assembly.Location).
        string baseDir = AppContext.BaseDirectory;
        yield return Path.Combine(baseDir, "runtimes", rid, "native");
        yield return baseDir;
    }

    private static string Rid() {
        string arch = RuntimeInformation.OSArchitecture switch {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            Architecture.X86 => "x86",
            // Ppc64le, LoongArch64, RiscV64, S390x, ... - the enum names lowercase into the matching RID arch,
            // so an unlisted architecture resolves to its own native directory instead of masquerading as x64.
            _ => RuntimeInformation.OSArchitecture.ToString().ToLowerInvariant(),
        };
        if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) return $"win-{arch}";
        if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX)) return $"osx-{arch}";
        return $"linux-{arch}";
    }

    private static string NativeFileName() {
        if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) return "stringzilla.dll";
        if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX)) return "libstringzilla.dylib";
        return "libstringzilla.so";
    }

    #region Find
    [LibraryImport(Lib)] internal static partial int sz_find_best(nint haystack, nuint hLen, nint needle, nuint nLen, nint* match, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_rfind_best(nint haystack, nuint hLen, nint needle, nuint nLen, nint* match, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_find_byte_best(nint haystack, nuint hLen, nint needle, nint* match, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_rfind_byte_best(nint haystack, nuint hLen, nint needle, nint* match, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_find_byteset_best(nint haystack, nuint hLen, nint set, nint* match, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_rfind_byteset_best(nint haystack, nuint hLen, nint set, nint* match, ulong caps, nint stream);

    #endregion

    #region Compare
    [LibraryImport(Lib)] internal static partial int sz_equal_best(nint a, nint b, nuint len, int* equal, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_order_best(nint a, nuint aLen, nint b, nuint bLen, int* ordering, ulong caps, nint stream);

    #endregion

    #region Hash
    [LibraryImport(Lib)] internal static partial int sz_hash_best(nint text, nuint len, ulong seed, ulong* hash, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_bytesum_best(nint text, nuint len, ulong* checksum, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_hash_state_init_best(nint state, ulong seed, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_hash_state_update_best(nint state, nint text, nuint len, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_hash_state_digest_best(nint state, ulong* hash, ulong caps, nint stream);

    #endregion

    #region Capabilities and Metadata
    [LibraryImport(Lib)] internal static partial int sz_capabilities_detected_cpu(ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_compiled_cpu(ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_enabled_cpu(ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_configure_thread_cpu(ulong capabilities);
    [LibraryImport(Lib)] internal static partial int sz_count_devices_cuda(nuint* count);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_detected_cuda(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_compiled_cuda(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_enabled_cuda(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_count_devices_rocm(nuint* count);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_detected_rocm(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_compiled_rocm(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_enabled_rocm(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_count_devices_metal(nuint* count);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_detected_metal(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_compiled_metal(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial int sz_capabilities_enabled_metal(nuint ordinal, ulong* capabilities);
    [LibraryImport(Lib)] internal static partial nuint sz_capabilities_name(ulong capabilities, byte* buffer, nuint capacity);
    [LibraryImport(Lib)] internal static partial int sz_version_major();
    [LibraryImport(Lib)] internal static partial int sz_version_minor();
    [LibraryImport(Lib)] internal static partial int sz_version_patch();

    #endregion

    #region UTF-8 Codepoints
    [LibraryImport(Lib)] internal static partial int sz_utf8_count_best(nint text, nuint len, nuint* count, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_seek_best(nint text, nuint len, nuint n, nint* position, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_decode_best(nint text, nuint len, nint runes, nuint cap, nint unpacked, nuint* consumed, ulong caps, nint stream);

    #endregion

    #region UTF-8 Segmentation
    [LibraryImport(Lib)] internal static partial int sz_utf8_graphemes_best(nint text, nuint len, nint lengths, nuint cap, nuint* count, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_wordbreaks_best(nint text, nuint len, nint lengths, nuint cap, nuint* count, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_sentences_best(nint text, nuint len, nint lengths, nuint cap, nuint* count, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_linebreaks_best(nint text, nuint len, nint lengths, nuint cap, nuint* count, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_newlines_best(nint text, nuint len, nint offsets, nint lengths, nuint cap, nuint* count, nuint* consumed, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_whitespaces_best(nint text, nuint len, nint offsets, nint lengths, nuint cap, nuint* count, nuint* consumed, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_delimiters_best(nint text, nuint len, nint offsets, nint lengths, nuint cap, nuint* count, nuint* consumed, ulong caps, nint stream);

    #endregion

    #region UTF-8 Case Folding and Uncased
    [LibraryImport(Lib)] internal static partial int sz_utf8_uncased_fold_best(nint src, nuint len, nint dst, nuint* written, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_uncased_needle_init_best(nint needle, nuint nLen, SzUTF8UncasedNeedle* prepared, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_uncased_search_best(nint hay, nuint hLen, SzUTF8UncasedNeedle* needle, nint* match, nuint* matchLen, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_uncased_order_best(nint a, nuint aLen, nint b, nuint bLen, int* ordering, ulong caps, nint stream);

    #endregion

    #region Hash Extras, SHA-256, Random and Lookup
    [LibraryImport(Lib)] internal static partial int sz_hash_multiseed_best(nint text, nuint len, nint seeds, nuint count, nint hashes, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_sha256_state_init_best(nint state, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_sha256_state_update_best(nint state, nint data, nuint len, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_sha256_state_digest_best(nint state, nint digest, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_fill_random_best(nint text, nuint len, ulong nonce, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_strings_lookup_best(SzStringsView* strings, nuint* order, nuint count, byte* lut, SzStringsSpan* tape, nint workspace, nuint workspaceBytes, ulong caps, nint stream);

    #endregion

    #region UTF-8 Normalization
    [LibraryImport(Lib)] internal static partial int sz_utf8_normalize_best(nint src, nuint len, int form, nint dst, nuint* written, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_utf8_find_denormalized_best(nint src, nuint len, int form, nint* violation, ulong caps, nint stream);

    #endregion

    #region Collections
    [LibraryImport(Lib)] internal static partial int sz_sort_order_best(SzStringsView* strings, nuint top, int reverse, long* order, nint allocator, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_sort_uncased_order_best(SzStringsView* strings, nuint top, int reverse, long* order, nint allocator, ulong caps, nint stream);
    [LibraryImport(Lib)] internal static partial int sz_intersect_best(SzStringsView* first, SzStringsView* second, ulong seed, nuint* size, long* firstPositions, long* secondPositions, nint allocator, ulong caps, nint stream);

    #endregion
}

/// <summary>Mirrors C <c>sz_string_view_t</c>, which a <see cref="SzStringsView"/> accessor writes per index.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct SzStringView {
    public byte* Start;
    public nuint Length;
}

/// <summary>Mirrors C <c>sz_strings_view_t</c>: a 4-byte layout, the count, then a tape's bytes and offsets, or an
/// accessor's <c>get</c> and <c>handle</c>, 32 bytes on 64-bit targets.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct SzStringsView {
    public int Layout;
    public nuint Count;
    public void* First;
    public void* Second;

    public static SzStringsView U32Tape(byte* data, uint* offsets, nuint count) =>
        new() { Layout = 0, Count = count, First = data, Second = offsets };

    public static SzStringsView U64Tape(byte* data, ulong* offsets, nuint count) =>
        new() { Layout = 1, Count = count, First = data, Second = offsets };

    public static SzStringsView Accessor(
        delegate* unmanaged<void*, nuint*, nuint, SzStringView*, void> get, void* handle, nuint count) =>
        new() { Layout = 2, Count = count, First = get, Second = handle };
}

/// <summary>Mirrors C <c>sz_strings_span_t</c>, a writable tape: the layout, the count, the bytes of every string
/// together, then the bytes and the offsets.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct SzStringsSpan {
    public int Layout;
    public nuint Count;
    public nuint PayloadBytes;
    public byte* Data;
    public uint* Offsets;
}

/// <summary>Backs a <see cref="SzStringsView"/> accessor over (start, length) ranges into one caller-pinned
/// buffer, viewing every segment where it lies.</summary>
internal unsafe struct SegmentRanges {
    public byte* Base;
    public long* Starts;
    public long* Lengths;

    /// <summary>Writes the views of a block of up to 64 segments, as <c>sz_strings_get_t</c> does.</summary>
    [UnmanagedCallersOnly]
    public static void Get(void* handle, nuint* indices, nuint count, SzStringView* views) {
        var ranges = (SegmentRanges*)handle;
        for (nuint position = 0; position < count; position++) {
            nuint index = indices[position];
            views[position].Start = ranges->Base + ranges->Starts[index];
            views[position].Length = (nuint)ranges->Lengths[index];
        }
    }
}
