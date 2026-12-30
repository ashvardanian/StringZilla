# StringZilla for C#

Zero-copy .NET bindings for StringZilla.
SIMD-accelerated search, comparison, hashing, UTF-8 segmentation, case-folding, normalization, and sorting, operating directly on UTF-8 `byte` spans with no UTF-16 transcode and no copy.

## Installation

Add the package from NuGet, which bundles the native library for each supported platform:

```sh
dotnet add package StringZilla
```

The package targets .NET 10+ (`net10.0`) and is NativeAOT- and trimming-compatible.
Native libraries for `win-x64`, `linux-x64`, `osx-arm64`, and more are bundled in the package.

```csharp
using StringZilla;

ReadOnlySpan<byte> text = "the quick brown fox"u8;
long position = Sz.Find(text, "brown"u8);    // first match, as a UTF-8 byte offset
ulong digest = Sz.Hash(text);                // fast 64-bit AES hash
```

All offsets are UTF-8 byte offsets, not UTF-16 char indices.
The zero-copy surface is `ReadOnlySpan<byte>`; `string` overloads transcode and are a convenience, not the fast path.
Buffer-filling operations write into a caller-provided `Span<T>` and return a count, so steady-state usage allocates nothing.

## Searching and Counting

Search a span of UTF-8 bytes for a needle from either end, or for any byte of a set:

```csharp
long position = Sz.Find(haystack, needle);            // first match, or -1 (cf. MemoryExtensions.IndexOf)
long last = Sz.RFind(haystack, needle);
Byteset vowels = Byteset.FromBytes("aeiou"u8);
long anyVowel = Sz.FindByteset(haystack, ref vowels); // first byte in the set (cf. SearchValues<byte>)
```

## Comparison and Equality

Compare two byte spans for equality or for their lexicographic order:

```csharp
bool same = Sz.Equal(left, right);      // cf. ReadOnlySpan<byte>.SequenceEqual
int ordering = Sz.Order(left, right); // -1 / 0 / 1 (cf. SequenceCompareTo)
```

## Hashing and Checksums

Hash a span in one call or chunk by chunk through a `Hasher`, or take its SHA-256:

```csharp
ulong digest = Sz.Hash(data, seed: 42);

using Hasher hasher = new(seed: 42); // streaming
hasher.Update(firstChunk);
hasher.Update(secondChunk);
ulong streamed = hasher.Digest();

byte[] sha = SHA256.Hash(data); // cf. System.Security.Cryptography.SHA256
```

## Unicode Segmentation

The segmentation primitive is allocation-free: it fills the caller's span with segment lengths and returns the count.
Segments tile the text, so each starts where the previous one ended.

```csharp
long runeCount = Sz.UTF8Count(text);           // cf. counting System.Text.Rune
int decoded = Sz.UTF8Decode(text, codepoints); // fill a Span<int>; ill-formed or truncated -> U+FFFD

Span<long> lengths = stackalloc long[64];
int count = Sz.Segment(text, Sz.SegmentKind.Wordbreaks, lengths); // UAX-29
ReadOnlySpan<byte> rest = text;
foreach (long length in lengths[..count]) {
    Use(rest[..(int)length]);
    rest = rest[(int)length..];
}
// Kinds: Graphemes (cf. StringInfo), Wordbreaks, Sentences, Linebreaks (UAX-14)
```

Codepoints count scalar values, not bytes or UTF-16 chars.
Segmentation _tiles_ the text — every byte belongs to exactly one segment — and a grapheme cluster can span several codepoints.

```csharp
Sz.UTF8Count("你好世界"u8); // 4 codepoints
Sz.UTF8Count("Hello🌍"u8);  // 6 — the astral emoji is one scalar

foreach (var cluster in Sz.UTF8Graphemes("👍🏽🇺🇸"u8)) Use(cluster); // 2 clusters: 👍🏽 (emoji + skin tone), 🇺🇸 (flag)
foreach (var word in Sz.UTF8Wordbreaks("Hello, 世界"u8)) Use(word); // Latin run, then CJK run
```

## Splitting and Partitioning

The iterators are lazy and allocation-free: each is a `ref struct` enumerator yielding zero-copy `ReadOnlySpan<byte>` views, so a `foreach` never touches the heap.
The codepoint and segmentation iterators batch 64 boundaries per native call; the substring and byte-set splits and the match iterators advance one `find` at a time.
Policies are fluent methods on the returned value.

```csharp
foreach (Rune rune in Sz.UTF8Runes(text)) Use(rune);     // cf. string.EnumerateRunes
foreach (var word in Sz.UTF8Wordbreaks(text)) Use(word); // also UTF8Graphemes/UTF8Sentences/UTF8Linebreaks

foreach (var field in Sz.Split(line, ","u8)) Use(field);                   // cf. string.Split, but zero-copy
foreach (var part in Sz.RSplit(path, "/"u8).WithMaxSplit(1)) Use(part);    // from the end, at most one split
foreach (var token in Sz.SplitByteset(text, separators)) Use(token);       // split on any byte in a Byteset
foreach (var line in Sz.UTF8SplitWhitespaces(text).SkipEmpty()) Use(line); // collapse whitespace runs

foreach (long at in Sz.Matches(haystack, "ab"u8)) Use(at);        // every offset; .Overlapping() for overlaps
foreach (var m in Sz.UTF8UncasedMatches(haystack, "ß"u8)) Use(m); // caseless; m.Offset, m.Length

var (before, separator, after) = Sz.Partition(text, "="u8); // split at the first "="
```

`WithMaxSplit(n)` stops after `n` separators: `0` yields the whole text, and a negative `n`, the default, splits at every separator.
An empty separator yields the whole text, a trailing separator leaves a final empty segment unless `.SkipEmpty()`, and an empty needle matches at every offset up to and including the end, or at every codepoint boundary when uncased.

## Case Folding and Normalization

Case folding fills a gap: .NET has no public Unicode case-folding API.

```csharp
byte[] folded = Sz.UTF8UncasedFold("Straße"u8);                              // -> "strasse"
long position = Sz.UTF8UncasedSearch(haystack, "WÖRLD"u8, out long matched); // caseless search

using UTF8UncasedNeedle needle = new("fox"u8); // prepared once, reusable across haystacks and threads
needle.SearchIn(document, out long matchLength);

byte[] composed = Sz.UTF8Normalize(text, Sz.NormalForm.NFC);          // cf. string.Normalize
int written = Sz.UTF8Normalize(text, Sz.NormalForm.NFC, destination); // allocation-free variant

Sz.UTF8Normalize("é"u8, Sz.NormalForm.NFC);               // "e" + U+0301 -> precomposed "é"
Sz.UTF8Normalize("ﬁ"u8, Sz.NormalForm.NFKC);              // ligature "ﬁ" -> "fi"
Sz.UTF8Normalize("Straße"u8, Sz.NormalForm.NFKCCasefold); // NFKC with case folding -> "strasse", for caseless keys
```

## Sorting and Sets

These take a caller-provided result buffer and return the count; allocating convenience overloads also exist.

```csharp
long[] order = new long[items.Count];
int sorted = Sz.SortOrder(items, order, top: 10, uncased: true); // cf. Array.Sort + StringComparer.Ordinal

Span<long> lineOrder = stackalloc long[lineCount];
Sz.SortOrder(buffer, starts, lengths, lineOrder); // sort one buffer's segments without a byte[][]

long[] firstPositions = new long[Math.Min(left.Count, right.Count)];
long[] secondPositions = new long[firstPositions.Length];
int matches = Sz.Intersect(left, right, firstPositions, secondPositions); // matching index pairs
```

A failed native call throws `StatusException`, whose `Status` is the C `sz_status_t` code and `StatusName` its enumerator name.

## Runtime Dispatch

A `Device` is the host CPU or one GPU, by its runtime's own ordinal, and reports capability bitmasks with the serial fallback at bit 0.
Every call of this binding dispatches to the best kernel among the CPU's enabled capabilities; a GPU device only reports its masks here.

```csharp
Device cpu = Device.CPU;
ulong enabled = cpu.CapabilitiesEnabled;                      // what dispatch uses
Console.WriteLine(Sz.CapabilitiesName(enabled));              // like "serial,neon,neonaes,neonsha"
ulong gpus = Device.CountDevices(DeviceKind.Metal);           // zero without a Metal GPU
ulong metal = new Device(DeviceKind.Metal, 0).CapabilitiesEnabled;
Console.WriteLine(Sz.Version);
```

- `Device.CPU` is the host CPU, which every build has, and `new Device(kind, ordinal)` is device `ordinal` of `DeviceKind.CUDA`, `ROCm` or `Metal`.
- `Device.CountDevices(kind)` is how many devices of `kind` the process sees: one CPU, or the GPUs its runtime counts, zero without one.
- `CapabilitiesDetected` is what the device can execute, from CPUID or HWCAP on the CPU.
- `CapabilitiesCompiled` is what this binary contains for the device, from the ISA probes at build time and, on a GPU, the codes each unit carries.
- `CapabilitiesEnabled` is what dispatch uses, both axes at once, and on the CPU always contains serial.
- `ConfigureThread(capabilities)` prepares the calling thread for the kernels of `capabilities`, usually `CapabilitiesEnabled`, once per thread that runs them.
- `Sz.CapabilitiesName(capabilities)` spells a mask as comma-separated capability names.

Reach for `CapabilitiesEnabled` unless you specifically mean one of the raw axes.
`CapabilitiesDetected` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.
A `StatusException` reports misuse: `sz_missing_gpu_k` for an ordinal past the last device of its kind, and `sz_missing_kernel_k` for `ConfigureThread` on a GPU, which keeps no thread state.
