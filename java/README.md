# StringZilla for Java

Zero-copy Java bindings for StringZilla via the Foreign Function & Memory API (FFM, JDK 25+), with no JNI.
SIMD-accelerated search, comparison, hashing, UTF-8 segmentation, case-folding, normalization, and sorting, operating directly on UTF-8 bytes.

## Installation

Declare the artifact in a Maven `pom.xml`, or under the same coordinates in Gradle:

```xml
<dependency>
  <groupId>com.github.ashvardanian</groupId>
  <artifactId>stringzilla</artifactId>
  <version>6.0.0-rc.1</version>
</dependency>
```

The bindings require JDK 25+ and native access enabled at launch.

```sh
java --enable-native-access=ALL-UNNAMED ...
```

With that in place, search and hash UTF-8 byte arrays directly:

```java
import com.stringzilla.Sz;
import static java.nio.charset.StandardCharsets.UTF_8;

byte[] text = "the quick brown fox".getBytes(UTF_8);
long position = Sz.find(text, "brown".getBytes(UTF_8)); // first match, as a UTF-8 byte offset
long digest = Sz.hash(text);                            // fast 64-bit AES hash
```

All offsets are UTF-8 byte offsets, not UTF-16 char indices.
Value operations (`hash`, `equal`, `order`) read on-heap `byte[]` in place via `critical` downcalls, while large off-heap buffers (memory-mapped files, columnar data) are fully zero-copy via `MemorySegment`.
Buffer-filling operations write into caller-provided arrays and return a count, so steady-state usage allocates nothing.

## Searching and Counting

Find a needle in a byte array, or count the code points of UTF-8 text:

```java
long position = Sz.find(haystack, needle); // first match, or -1 (cf. String.indexOf, on bytes)
long runeCount = Sz.utf8Count(text);       // cf. String.codePointCount
```

## Comparison and Equality

Compare two byte arrays for equality or for their lexicographic order:

```java
boolean same = Sz.equal(left, right);  // cf. Arrays.equals
int ordering = Sz.order(left, right); // -1 / 0 / 1
```

## Hashing and Checksums

Hash an array in one call or chunk by chunk through a `Hasher`, or take its SHA-256:

```java
long digest = Sz.hash(data, 42);

try (Sz.Hasher hasher = new Sz.Hasher(42)) { // streaming
    hasher.update(firstChunk).update(secondChunk);
    long streamed = hasher.digest();
}

byte[] sha = Sz.SHA256.hash(data); // cf. MessageDigest "SHA-256"
```

## Unicode Segmentation

The segmentation primitive is allocation-free: it fills the caller's array with segment lengths and returns the count.
Segments tile the text, so each starts where the previous one ended.

```java
int decoded = Sz.utf8Decode(text, codepoints); // fill an int[]; ill-formed or truncated -> U+FFFD

long[] lengths = new long[64];
int count = Sz.segment(text, 0, text.length, Sz.SegmentKind.WORDBREAKS, lengths); // UAX-29
int start = 0;
for (int segment = 0; segment < count; segment++) {
    use(text, start, (int) lengths[segment]);
    start += (int) lengths[segment];
}
```

Codepoints count scalar values, not bytes or UTF-16 chars.
Segmentation _tiles_ the text — every byte belongs to exactly one segment — and a grapheme cluster can span several codepoints.

```java
Sz.utf8Count("你好世界".getBytes(UTF_8)); // 4 codepoints
Sz.utf8Count("Hello🌍".getBytes(UTF_8));  // 6 — the astral emoji is one scalar

for (MemorySegment cluster : Sz.utf8Graphemes("👍🏽🇺🇸".getBytes(UTF_8))) use(cluster); // 👍🏽 (emoji + skin tone), 🇺🇸 (flag)
for (MemorySegment word : Sz.utf8Wordbreaks("Hello, 世界".getBytes(UTF_8))) use(word); // Latin run, then CJK run
```

## Splitting and Partitioning

Every factory takes an on-heap `byte[]` or any `MemorySegment` (e.g. an off-heap Spark `UTF8String`, a direct `ByteBuffer`, or an mmap'd file).
The word, grapheme, sentence, line-break, and separator-token iterators are always zero-copy and batch 64 boundaries per native call.
The substring and byte-set splits (`split`/`rsplit`/`splitByteset`) and the match iterators scan native segments in place; for on-heap inputs they copy the text off-heap once per `cursor()`, because pointer-returning finds need a stable address that the JVM does not expose for heap memory.
The `Iterable`/`Stream` adapters are the ergonomic path; a `cursor()` (a `boolean next()` plus `startOffset()`/`length()`) is the zero-allocation escape hatch.

```java
Sz.utf8Runes(text).forEach(this::use);                        // IntStream of codepoints
for (MemorySegment word : Sz.utf8Wordbreaks(text)) use(word); // also utf8Graphemes/utf8Sentences/utf8Linebreaks

for (MemorySegment field : Sz.split(line, comma)) use(field);                   // cf. String.split, zero-copy
for (MemorySegment part : Sz.rsplit(path, slash).withMaxSplit(1)) use(part);    // from the end
for (MemorySegment token : Sz.splitByteset(text, separators)) use(token);       // any byte in a Byteset
for (MemorySegment line : Sz.utf8SplitWhitespaces(text).skipEmpty()) use(line); // collapse runs

long[] offsets = Sz.matches(haystack, needle).toArray();             // every offset; .overlapping() for overlaps
Sz.utf8UncasedMatches(haystack, needle).stream().forEach(this::use); // caseless; UTF8UncasedMatch.offset/length

Sz.Partition parts = Sz.partition(text, equals); // (before, separator, after)
```

`withMaxSplit(n)` stops after `n` separators: `0` yields the whole text, and a negative `n`, the default, splits at every separator.
An empty separator yields the whole text, a trailing separator leaves a final empty segment unless `.skipEmpty()`, and an empty needle matches at every offset up to and including the end, or at every codepoint boundary when uncased.

The zero-allocation cursor, e.g. to sort a file's lines without materializing them:

```java
Sz.TokenSplitter splitter = Sz.utf8SplitNewlines(buffer).cursor();
while (splitter.next()) record(splitter.startOffset(), splitter.length());
```

## Case Folding and Normalization

Case folding fills a gap: the JDK ships no Unicode case folding.

```java
byte[] folded = Sz.utf8UncasedFold("Straße".getBytes(UTF_8));       // → "strasse" (ß folds to ss)
Sz.UTF8UncasedMatch match = Sz.utf8UncasedSearch(haystack, needle); // caseless search

byte[] composed = Sz.utf8Normalize("é".getBytes(UTF_8), Sz.NormalForm.NFC);   // "e" + U+0301 → "é"
byte[] ascii = Sz.utf8Normalize("ﬁ".getBytes(UTF_8), Sz.NormalForm.NFKC);     // ligature "ﬁ" → "fi"
byte[] key = Sz.utf8Normalize("Straße".getBytes(UTF_8), Sz.NormalForm.NFKC_CASEFOLD); // → "strasse"
```

## Sorting and Sets

Sort a list of byte arrays, or the segments of one buffer, into a permutation, and intersect two lists into their matching index pairs:

```java
long[] order = new long[items.size()];
int sorted = Sz.sortOrder(items, order, false, 0, false); // stable permutation over List<byte[]>

long[] lineOrder = new long[lineCount];
Sz.sortOrder(buffer, starts, lengths, lineOrder, false, 0, false); // sort one buffer's segments

long[] firstPositions = new long[Math.min(left.size(), right.size())];
long[] secondPositions = new long[firstPositions.length];
int matches = Sz.intersect(left, right, firstPositions, secondPositions); // matching index pairs
```

A failed native call throws `Sz.StatusException`, whose `status()` is the C `sz_status_t` code and `statusName()` its enumerator name.

## Memory Operations

Every operation accepts an on-heap `byte[]` or any `MemorySegment`.
Whether the input is read in place or copied once is determined by what the native kernel returns, not by the binding.

Value- and offset-returning operations are always zero-copy, on heap or off-heap.
They are linked with the FFM _critical_ option, so the JVM lets the kernel read the array in place with no thread-state transition.
This covers `hash`, `bytesum`, `equal`, `order`, and the `Hasher`; codepoints (`utf8Runes`, `utf8Decode`); segmentation (`utf8Wordbreaks`, `utf8Graphemes`, `utf8Sentences`, `utf8Linebreaks`) and the separator-token splits (`utf8SplitNewlines`, `utf8SplitWhitespaces`, `utf8SplitDelimiters`); `utf8UncasedFold` and `utf8Normalize`; and `sortOrder` / `intersect`.

Pointer-returning search copies an on-heap input once.
`find` / `rfind` / `findByteset`, the substring and byte-set splits (`split`, `rsplit`, `splitByteset`), `matches`, `utf8UncasedMatches`, and `partition` locate a match by pointer, and the JVM does not expose the address of pinned heap memory — so an on-heap `byte[]` (or a heap-backed `MemorySegment`, e.g. a Lucene `BytesRef`) is copied off-heap once before scanning.
That is one linear copy of the haystack per call, or per `cursor()` for the iterators, never per match.
Pass a native `MemorySegment` (an off-heap `Arena`, a direct `ByteBuffer`, an `MMapDirectory` slice, or a Spark Tungsten row) and these run fully in place with no copy.

| Input                                  | Value / offset ops | Pointer search |
| :------------------------------------- | :----------------: | :------------: |
| on-heap `byte[]`                       |     zero-copy      |  copies once   |
| heap `MemorySegment` (e.g. `BytesRef`) |     zero-copy      |  copies once   |
| native `MemorySegment` (off-heap)      |     zero-copy      |   zero-copy    |

The copy exists only because the JVM hides the address of pinned heap memory.
For repeated pointer searches over the same large on-heap buffer, wrap it in a native `MemorySegment` once and reuse it.

## Zero-Copy with Apache Lucene

Lucene terms are UTF-8 already (`BytesRef`), so StringZilla reads the backing bytes directly.
Value operations such as `hash` and `order` run with no copy; pointer searches copy a heap `BytesRef` once (see [Memory Operations](#memory-operations)).
This is ideal in custom codecs, comparators, or analysis components.

```java
import org.apache.lucene.util.BytesRef;
import java.lang.foreign.MemorySegment;

BytesRef term = termsEnum.term();                                                         // {bytes, offset, length}
MemorySegment view = MemorySegment.ofArray(term.bytes).asSlice(term.offset, term.length); // zero-copy view
long termHash = Sz.hash(view, 0);
long position = Sz.find(view, "prefix".getBytes(UTF_8));
```

For index data read through `MMapDirectory`, the bytes are already off-heap `MemorySegment`s, so they can be passed straight in for fully zero-copy scans.

## Zero-Copy with Apache Spark

Spark's `UTF8String` (Tungsten) is UTF-8 and exposes its backing memory.
Wrap it into a `MemorySegment` to run StringZilla inside Catalyst expressions or a native execution engine.

```java
import org.apache.spark.unsafe.types.UTF8String;
import java.lang.foreign.MemorySegment;

UTF8String value = row.getUTF8String(column);
MemorySegment view = (value.getBaseObject() == null)
        ? MemorySegment.ofAddress(value.getBaseOffset()).reinterpret(value.numBytes())  // off-heap (Tungsten)
        : MemorySegment.ofArray((byte[]) value.getBaseObject())                         // on-heap
                .asSlice(value.getBaseOffset() - 16, value.numBytes());                 // 16 = Unsafe.ARRAY_BYTE_BASE_OFFSET
long digest = Sz.hash(view, 0);
```

`UTF8String` lives in `org.apache.spark.unsafe`, a low-level surface best used at the Catalyst-expression or native-engine level rather than from ordinary UDFs.
A plain UDF receives a decoded `java.lang.String`, which is UTF-16 and would transcode.

## Devices and Capabilities

Every call dispatches to the fastest kernel among the CPU's enabled capabilities, a bitmask with one bit per SIMD capability.
A `Sz.Device` reports those masks for the host CPU, or for a GPU by its runtime's own ordinal:

```java
Sz.Device cpu = Sz.Device.cpu();
long enabled = cpu.capabilitiesEnabled();                  // what dispatch uses
System.out.println(Sz.capabilitiesName(enabled));          // e.g. "serial,haswell,skylake,icelake"
System.out.println(Sz.version());
```

`capabilitiesEnabled()` is the one you usually want, and derives from two independent axes:

- `capabilitiesDetected()`: what this device can execute.
- `capabilitiesCompiled()`: what this build contains for the device, from the ISA probes at build time and, on a GPU, the codes each unit carries.
- `capabilitiesEnabled()`: what dispatch uses, both axes at once.

`capabilitiesDetected()` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.
The enabled set always keeps the serial fallback, bit `1`.
`capabilitiesName(mask)` spells any mask as comma-separated capability names, like `"serial,neon"`.
`configureThread(capabilities)` prepares the calling thread for the kernels of `capabilities`, usually `capabilitiesEnabled()`, and belongs at the start of every thread that runs them.

GPUs only report their masks here, since no call of this binding runs on one:

```java
long gpus = Sz.Device.countDevices(Sz.DeviceKind.METAL);            // zero without a Metal device
Sz.Device gpu = new Sz.Device(Sz.DeviceKind.METAL, 0);
System.out.println(Sz.capabilitiesName(gpu.capabilitiesEnabled())); // e.g. "metal"
```

`Device.countDevices(kind)` is one for the CPU and whatever the GPU runtime counts otherwise.
Constructing a `Device` past the last ordinal of its kind throws a `StatusException` with `sz_missing_gpu_k`.
`configureThread` on a GPU throws one with `sz_missing_kernel_k`, as GPUs keep no thread state of their own.
