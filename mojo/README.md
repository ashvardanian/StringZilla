# StringZilla for Mojo

StringZilla's Mojo package binds the C interface in `c/stringzilla/`, opening the shared library with `dlopen` rather than linking it, so a consumer builds with no linker flags of its own.
It covers every family of the library:

- __Single-string verbs__ search, compare, hash, encrypt, normalize and segment one text.
- __Collection verbs__ escape, split, join, sort and intersect many strings in Apache Arrow tapes, lists or views.
- __Engines__ prepare a batch of queries once for edit distances, N-gram overlaps, substrings, regular expressions, and JSON and XML paths.

Outputs and workspaces belong to the caller, and every verb takes the stream it runs on after its operands.

## Installation

The package needs Mojo 1.3, through [Pixi](https://pixi.sh), on Linux x86-64, Linux AArch64 or macOS on Apple silicon.
Pixi builds it from source, and the library arrives as its run dependency, in the environment prefix `mojo build` bakes as runpath:

```toml
[workspace]
preview = ["pixi-build"]

[dependencies]
stringzilla_mojo = { git = "https://github.com/ashvardanian/StringZilla", subdirectory = "mojo", tag = "v6.0.0-rc.1" }
```

From a checkout, `pixi run test` builds the library through the repository's CMake preset and runs `mojo/test.mojo` against it.
Any CMake option goes to `configure` once and stays for every later run:

```sh
pixi run configure -D STRINGZILLA_MARCH=native
pixi run test
```

A project installing the package passes the same options as `package.build.config.extra-args` of its `stringzilla` dependency, since Pixi hides the shell's variables from package builds.
To use a library you built yourself, put its folder on the loader's path, such as `LD_LIBRARY_PATH`:

```sh
cmake --preset release_shared
cmake --build --preset release_shared --target stringzilla_shared
LD_LIBRARY_PATH=build_release_shared mojo run -I mojo program.mojo
```

## Types

`StringView` borrows bytes, and strings, literals, `List[UInt8]` and `Span[UInt8]` convert into one where a verb takes it.
`StringsView` borrows a collection: `StringsView.of` takes a list of strings, a list of `StringView`, or the data and offsets of an Arrow tape.
Lists are read through a callback, so GPUs take tapes alone.
`StringsSpan.of` lends a verb the data and offsets of a tape to write, and `Strings` owns such a tape through an allocator.
Every failure raises `Error`, whose `status` names what the library returned:

```mojo
from stringzilla import CPUStream, Library, Status, StringsView

def main() raises:
    var cpu = CPUStream(Library())
    var words: List[String] = ["one", "three"]
    print(len(StringsView.of(words)), cpu.library().status_name(Status.INVALID_UTF8))

    var data = List("onethree".as_bytes())
    var offsets: List[UInt32] = [0, 3, 9]
    try:
        _ = StringsView.of(data, offsets)
    except error:
        print(error.status == Status.UNEXPECTED_DIMENSIONS)  # True, as the last offset is past the bytes
```

## Searching and Counting

Searches return a byte offset from the start of the haystack, even from its end, or `None`.
`skip` passes over that many bytes at the start:

```mojo
from stringzilla import Byteset, CPUStream, Library, find, find_byteset, rfind_byte

def main() raises:
    var cpu = CPUStream(Library())
    var text = "Hello, world, world!"
    print(find(text, "world", cpu).value(), find(text, "world", cpu, skip=8).value())  # 7 14
    print(rfind_byte(text, UInt8(ord(",")), cpu).value(), Bool(find(text, "moon", cpu)))  # 12 False
    print(find_byteset(text, Byteset("aeiou"), cpu).value())  # 1
```

`find_strings` searches a whole column, and writes -1 for the strings without a match.

### Counting UTF-8 Characters

`utf8_count` counts runes, and `utf8_seek` finds the byte where a rune starts:

```mojo
from stringzilla import CPUStream, Library, utf8_count, utf8_seek

def main() raises:
    var cpu = CPUStream(Library())
    print(utf8_count("Hello🌍", cpu), utf8_seek("Hello🌍", 5, cpu).value())  # 6 5
```

Over a `StringsView`, `utf8_count_strings` also validates, and names the first string that is not UTF-8.

### Comparison and Equality

`equal` and `order` compare bytes, and `utf8_uncased_order` compares case-folded runes:

```mojo
from stringzilla import CPUStream, Library, Ordering, equal, order, utf8_uncased_order

def main() raises:
    var cpu = CPUStream(Library())
    print(equal("abc", "abc", cpu), order("apple", "banana", cpu) == Ordering.LESS)  # True True
    print(utf8_uncased_order("Hello", "HELLO", cpu) == Ordering.EQUAL)  # True
```

## Splitting and Partitioning

`split_byteset` cuts a text at every byte of a set, and yields spans of that text without allocating:

```mojo
from stringzilla import Byteset, CPUStream, Library, split_byteset, utf8_count

def main() raises:
    var cpu = CPUStream(Library())
    var text = "first\n\nthird\n"
    for number, line in enumerate(split_byteset(text, Byteset("\n"), cpu)):
        print(number, utf8_count(line, cpu))  # 0 5, 1 0, 2 5, 3 0
```

Empty parts are kept, so a text ending in a separator yields one last empty part.
The iterator borrows the text and the stream, so both outlive the loop.

`strings_split` copies the parts into a tape instead, for GPUs and Arrow.
`strings_split_lines` does the same at every break of Python's `str.splitlines`, Unicode separators included, so it is no replacement for a split at `\n`.

## Transforming Text

A verb that writes strings takes a tape and a workspace, and never allocates.
Its `_workspace` twin sizes both from the number of strings and their bytes; on the CPU the workspace is empty.
A payload too small is no error: every offset is still written, and the last one is the size to retry with.

### Lookup Table Translation

`strings_lookup` replaces every byte through a table of 256:

```mojo
from stringzilla import CPUStream, HeapAllocator, Library, Strings, StringsView, strings_lookup

def main() raises:
    var cpu = CPUStream(Library())
    var table = Array[UInt8, 256](fill=0)
    for byte in range(256):
        table[byte] = UInt8(byte - 32) if 97 <= byte < 123 else UInt8(byte)
    var words: List[String] = ["shout", "it"]
    var loud = Strings[DType.uint32, HeapAllocator](HeapAllocator(), count=2, payload_bytes=7)
    var workspace = List[UInt8]()
    strings_lookup(StringsView.of(words), table, loud.span(), workspace, cpu)
    var shouted = loud.view()
    print(StringSpan(unsafe_from_utf8=shouted[0]))  # SHOUT
```

### Case Folding and Normalization

`utf8_normalize` and `utf8_uncased_fold` write one text into a target that holds the worst case, and count the bytes written:

```mojo
from stringzilla import CPUStream, Library, NormalForm, utf8_find_denormalized, utf8_normalize, utf8_uncased_fold

def main() raises:
    var cpu = CPUStream(Library())
    var text = String("Straße")
    var target = List[UInt8](length=text.byte_length() * NormalForm.NFC.growth(), fill=0)
    var written = 0
    utf8_uncased_fold(text, target, written, cpu)
    print(StringSpan(unsafe_from_utf8=target[:written]))  # strasse
    utf8_normalize(text, NormalForm.NFC, target, written, cpu)
    print(written)  # 7
    print(Bool(utf8_find_denormalized(text, NormalForm.NFC, cpu)))  # False
```

### Transforming Collections

`strings_escape`, `strings_unescape`, `strings_normalize` and `strings_to_tape` follow the same shape, `strings_to_rows` pads strings into rows of one width, and `strings_join` writes columns row by row.
`strings_join` measures when its output is empty, and then takes exactly that many bytes:

```mojo
from stringzilla import CPUStream, Library, StringsView, StringView, strings_join

def main() raises:
    var cpu = CPUStream(Library())
    var names: List[String] = ["Ada", "Grace"]
    var years: List[String] = ["1815", "1906"]
    comptime both = origin_of(names, years)
    var columns: List[StringsView[both]] = [
        StringsView.of(names).unsafe_origin_cast[both](),
        StringsView.of(years).unsafe_origin_cast[both](),
    ]
    var frames: List[StringView[ImmStaticOrigin]] = ["", ",", ""]
    var csv = List[UInt8]()
    csv.resize(strings_join(columns, frames, "\n", csv, cpu), 0)
    _ = strings_join(columns, frames, "\n", csv, cpu)
    print(StringSpan(unsafe_from_utf8=csv))  # Ada,1815 and Grace,1906 on two lines
```

### Uncased UTF-8 Search

`UTF8UncasedNeedle` prepares a needle once, and `utf8_uncased_search` returns the offset and the length of a match, which folding may change:

```mojo
from stringzilla import CPUStream, Library, UTF8UncasedNeedle, utf8_uncased_search

def main() raises:
    var cpu = CPUStream(Library())
    var needle = UTF8UncasedNeedle("straße", cpu)
    var found = utf8_uncased_search("die STRASSE", needle, cpu).value()
    print(found.offset, found.length)  # 4 7
```

## Hashing and Checksums

`hash` gives the same 64 bits on every platform, `hash_multiseed` prepares a text once for many seeds, and `hash_strings` takes a column:

```mojo
from stringzilla import CPUStream, Library, bytesum, hash, hash_multiseed

def main() raises:
    var cpu = CPUStream(Library())
    var seeds: List[UInt64] = [0, 42]
    var several = List[UInt64](length=2, fill=0)
    hash_multiseed("hello", seeds, several, cpu)
    print(several[1] == hash("hello", 42, cpu), bytesum("hi", cpu))  # True 209
```

### Incremental Hashing

`Hasher` takes a text in chunks and reaches the hash of the whole:

```mojo
from stringzilla import CPUStream, Hasher, Library, hash

def main() raises:
    var cpu = CPUStream(Library())
    var hasher = Hasher(0, cpu)
    hasher.update("Hello, ", cpu)
    hasher.update("world!", cpu)
    print(hasher.digest(cpu) == hash("Hello, world!", 0, cpu))  # True
```

### SHA-256 Checksums

`SHA256` has the same shape, and `sha256_multistate_update` advances many messages at once:

```mojo
from stringzilla import CPUStream, Library, SHA256

def main() raises:
    var cpu = CPUStream(Library())
    var checksum = SHA256(cpu)
    checksum.update("abc", cpu)
    var digest = checksum.digest(cpu)
    print(hex(digest[0]), hex(digest[31]))  # 0xba 0xad
```

### Random Fill

`fill_random` writes bytes the nonce alone decides, for tests and never for keys.

## Authenticated Encryption

`AES256GCMKey` encrypts a message and proves it with a tag, and decrypting under a wrong tag raises `AUTHENTICATION_FAILED` and leaves zeros.
A nonce never repeats under one key:

```mojo
from stringzilla import AES256GCMKey, AES256Nonce, AES256Secret, CPUStream, Library

def main() raises:
    var cpu = CPUStream(Library())
    var key = AES256GCMKey(AES256Secret(fill=7), cpu)  # a real secret comes from the system's random source
    var nonce = AES256Nonce(fill=1)
    var message = List("attack at dawn".as_bytes())
    var tag = key.encrypt_in_place(nonce, "header", message, cpu)
    key.decrypt_in_place(nonce, "header", message, tag, cpu)
    print(StringSpan(unsafe_from_utf8=message))  # attack at dawn
```

`AES256GCMEncryptor` and `AES256GCMDecryptor` take a message in chunks, and `AES256CTRKey` starts at any offset but proves nothing.

## Sorting and Sets

`sort_order` writes the permutation that sorts a collection, whole for a `top_count` of zero, and `sort_uncased_order` ignores case.
`intersect` pairs the strings two collections share:

```mojo
from stringzilla import CPUStream, Library, SortDirection, StringsView, intersect, sort_order

def main() raises:
    var cpu = CPUStream(Library())
    var fruits: List[String] = ["cherry", "apple", "banana"]
    var order = List[Int](length=3, fill=0)
    sort_order(StringsView.of(fruits), order, 0, SortDirection.ASCENDING, cpu)
    print(order)  # [1, 2, 0]

    var basket: List[String] = ["banana", "plum"]
    var firsts = List[Int](length=2, fill=0)
    var seconds = List[Int](length=2, fill=0)
    var shared = intersect(StringsView.of(fruits), StringsView.of(basket), 0, firsts, seconds, cpu)
    print(shared, firsts[0], seconds[0])  # 1 2 0
```

## Edit Distances

`LevenshteinEngine` prepares queries once and fills a row of distances per query, rows a stride of bytes apart.
Workspaces are aligned to 64 bytes, as every block of `HeapAllocator` is:

```mojo
from std.sys.info import size_of
from stringzilla import CPUStream, HeapAllocator, LevenshteinEngine, LevenshteinSymbol, Library, StringsView, Vector

def main() raises:
    var cpu = CPUStream(Library())
    var queries: List[String] = ["kitten"]
    var candidates: List[String] = ["mitten", "sitting"]
    var engine = LevenshteinEngine(StringsView.of(queries), LevenshteinSymbol.BYTES, cpu)
    var shape = engine.distances_workspace(candidates_count=2, candidates_bytes=13, stream=cpu)
    var workspace = Vector[DType.uint8, HeapAllocator](HeapAllocator(), shape.device.fastest_bytes)
    var distances = List[Int](length=2, fill=0)
    engine.distances(
        StringsView.of(candidates),
        symbol_counts=List[Int](),
        order=List[Int](),
        bound=Int.max,
        distances=distances,
        distances_stride=2 * size_of[Int](),
        workspace=workspace.span(),
        stream=cpu,
    )
    print(distances)  # [1, 3]
```

A `bound` stops counting early, and anything past it reads `bound + 1`.

## N-gram Overlaps

`NgramsEngine.overlaps` measures the share of a query's N-grams each candidate holds, and `sketches` writes MinHash sketches, for which the engine needs no queries:

```mojo
from stringzilla import CPUStream, HeapAllocator, Library, NgramsEngine, StringsView, Vector

def main() raises:
    var cpu = CPUStream(Library())
    var queries: List[String] = ["abcdefgh"]
    var candidates: List[String] = ["abcdefgh", "abcdefgx"]
    var widths: List[Int] = [4]
    var engine = NgramsEngine(StringsView.of(queries), widths, 0, cpu)
    var shape = engine.overlaps_workspace(2, 16, cpu)
    var workspace = Vector[DType.uint8, HeapAllocator](HeapAllocator(), shape.device.fastest_bytes)
    var shares = List[Float32](length=2, fill=0)
    engine.overlaps(StringsView.of(candidates), 1, shares, 8, 4, workspace.span(), cpu)
    print(shares)  # [1.0, 0.8]
```

## Multi-Pattern Search

`SubstringsEngine`, `RegexEngine` and `SubdocumentsEngine` share `contains`, `counts` and `search`, over literals, regular expressions, and RFC 9535 or XPath 1.0 paths.
`search` writes every offset whether or not the matches fit, so a call with no room for matches sizes the next one:

```mojo
from stringzilla import CaseSensitivity, CPUStream, HeapAllocator, Library, Match, RegexEngine, StringsView, Vector

def main() raises:
    var cpu = CPUStream(Library())
    var patterns: List[String] = ["([a-z]+)=([0-9]+)"]
    var malformed_index = 0
    var engine = RegexEngine(StringsView.of(patterns), CaseSensitivity.CASED, 0, malformed_index, cpu)
    var lines: List[String] = ["width=42 height=7", "none"]
    var shape = engine.workspace(2, 21, cpu)
    var workspace = Vector[DType.uint8, HeapAllocator](HeapAllocator(), shape.device.fastest_bytes)

    var matches = List[Match]()
    var offsets = List[Int](length=3, fill=0)
    var overflow = 0
    engine.search(StringsView.of(lines), matches, offsets, overflow, workspace.span(), cpu)
    matches.resize(offsets[2], Match(0, 0, 0, 0))
    engine.search(StringsView.of(lines), matches, offsets, overflow, workspace.span(), cpu)
    for found in matches:
        print(found.haystack_index, found.byte_offset, found.byte_length)  # 0 0 8, then 0 9 8
```

### Scoring and Rewriting

`SubstringsEngine.bm25_scores` scores documents against its needles as one query, and `replace` rewrites every match, for which its policy must leave no overlaps.
`RegexEngine.replace` names groups as `$1`, and `extract` locates them.

## Unicode Segmentation

`utf8_graphemes`, `utf8_wordbreaks`, `utf8_sentences` and `utf8_linebreaks` write the length of every segment, back to back from the start of the text:

```mojo
from stringzilla import CPUStream, Library, utf8_wordbreaks

def main() raises:
    var cpu = CPUStream(Library())
    var lengths = List[Int](length=16, fill=0)
    var count = utf8_wordbreaks("Hi, world", lengths, cpu)
    print(lengths[:count])  # [2, 1, 1, 5]
```

A call that fills its output resumes after the sum of the lengths.
`utf8_newlines`, `utf8_whitespaces` and `utf8_delimiters` write the offsets and lengths of separators, and return how many they found and the bytes they read.

### Low Level Decoding

`utf8_decode` unpacks runes until the text or the output ends, and returns the runes written and the bytes read:

```mojo
from stringzilla import CPUStream, Library, utf8_decode

def main() raises:
    var cpu = CPUStream(Library())
    var runes = List[UInt32](length=16, fill=0)
    var runes_count, bytes_consumed = utf8_decode("é1", runes, cpu)
    print(runes_count, bytes_consumed, runes[0])  # 2 3 233
```

## Runtime Dispatch

A `Stream` names the device a verb runs on and the capabilities it may use, and each call picks the best kernel among them:

```mojo
from stringzilla import Capability, CPUStream, Library, find

def main() raises:
    var library = Library()
    print(library.capabilities_name(library.capabilities_enabled[Capability.CPUS]()))
    var serial = CPUStream(library, capabilities=Capability.SERIAL)
    serial.configure_thread()
    print(find("Hello, world!", "world", serial).value())  # 7
```

### GPU Streams

`CUDAStream`, `HIPStream` and `MetalStream` queue the verbs with GPU kernels and return at once, and the rest raise `MISSING_KERNEL`, so results are read after `synchronize`.
Operands and results live in memory the device reaches, such as a `Vector` over a `CUDADeviceAllocator`.
`Library.count_devices` is zero without a vendor's GPUs, and creating its stream then raises `MISSING_GPU`.
`CUDAStream.adopt(library, ordinal, cuda_stream)` wraps a `cudaStream_t` another library made and never frees it, and `HIPStream` and `MetalStream` adopt theirs the same way.
