# StringZilla for Go

StringZilla is a SIMD-accelerated string library for modern CPUs, written in C 99 and using AVX2, AVX-512, Arm NEON, and SVE intrinsics to accelerate processing.
This package is a thin `cgo` binding, the `sz` package, over the precompiled StringZilla static library.

Unlike the standard `strings` package, StringZilla primarily targets byte-level binary data processing, with less emphasis on UTF-8 and locale-specific tasks.
Where it does expose UTF-8 helpers, they are documented as such below.

It requires Go 1.24 or newer to leverage the cgo directives `noescape` and `nocallback`.
Without those the latency of calling C functions from Go would be too high to be useful for string processing.

## Installation

Add the module to your project with `go get`:

```sh
go get github.com/ashvardanian/stringzilla/golang
```

The binding links `libstringzilla_static` through `cgo`, so programs carry it whole and need no shared library at runtime.
Build it with the `release_shared` preset and copy it next to the Go sources:

```sh
cmake --preset release_shared
cmake --build --preset release_shared --target stringzilla_static
cp build_release_shared/libstringzilla_static.a golang/
```

An archive elsewhere, like the one `STRINGZILLA_LIBRARY_DIR` names for the Rust crate, links through `CGO_LDFLAGS="-L$STRINGZILLA_LIBRARY_DIR"`.

Import it as:

```go
import sz "github.com/ashvardanian/stringzilla/golang"
```

## Devices and Capabilities

Every call runs on the CPU and dispatches to the best kernel of its enabled capabilities, those it executes and this binary contains:

```go
cpu := sz.CPU()
enabled, _ := cpu.CapabilitiesEnabled()   // what dispatch uses: detected on this CPU and compiled in
fmt.Println(enabled)                      // like "serial,neon,neonaes,neonsha"
fmt.Println(enabled.Contains(sz.CapNEON)) // test one capability
```

These signatures count and open devices, query their capabilities, and prepare a thread:

```go
func CPU() Device
func CountDevices(kind DeviceKind) (int, error)
func NewDevice(kind DeviceKind, ordinal int) (Device, error)
func (d Device) CapabilitiesDetected() (Capability, error)
func (d Device) CapabilitiesCompiled() (Capability, error)
func (d Device) CapabilitiesEnabled() (Capability, error)
func (d Device) ConfigureThread(capabilities Capability) (func(), error)
func (c Capability) Contains(capability Capability) bool
func (c Capability) String() string
```

A `Device` is the host CPU or one GPU of a runtime, `DeviceCUDA`, `DeviceROCm` or `DeviceMetal`, named by that runtime's own ordinal.
`CountDevices` counts them, zero without a GPU of that kind, and `NewDevice` fails past the last one.
`CapabilitiesDetected` and `CapabilitiesCompiled` report the two raw axes, what the device executes and what this binary contains for it.
`CapabilitiesEnabled` is both at once, and on the CPU always keeps `CapSerial`.
`ConfigureThread` pins the goroutine to an OS thread and prepares it for the kernels of its argument, returning the function that unpins it; it fails on a GPU, which has no thread state to configure.
Every capability is a typed `Capability` constant, like `CapSerial`, `CapHaswell`, `CapNEON`, `CapSVE2` or `CapCUDA`, and `CapCPUs`, `CapGPUs` and `CapAny` group them.
Verbs that allocate or take a device return an `error`, a `Status` such as `StatusMissingKernel`, `StatusMissingGPU` or `StatusInvalidUTF8` that `errors.Is` matches.
Verbs that only read their strings, such as `Find` and `Hash`, return plain values, and panic when the build leaves their kernel out.

## Searching and Counting

These functions mirror the corresponding helpers in the standard `strings` package, but operate on raw bytes.

```go
func Contains(haystack string, needle string) bool
func Find(haystack string, needle string) int64
func RFind(haystack string, needle string) int64
func FindByte(haystack string, needle byte) int64
func RFindByte(haystack string, needle byte) int64
func FindByteset(haystack string, byteset string) int64
func RFindByteset(haystack string, byteset string) int64
func Count(haystack string, needle string, overlap bool) int64
```

`Find` / `RFind` return the byte offset of the first / last match, or `-1` if absent.
`FindByte` / `RFindByte` do the same for a single byte.
`FindByteset` / `RFindByteset` find the first / last byte that belongs to the byte set `byteset`; note this is byte-set based, not Unicode-rune based like `strings.IndexAny`.
`Count` returns the number of matches, with `overlap` selecting overlapping versus non-overlapping counting; an empty `needle` yields `1 + len(haystack)`.

```go
haystack := "the quick brown fox"
sz.Contains(haystack, "brown")    // true
sz.Find(haystack, "brown")        // 10
sz.RFindByte(haystack, 'o')       // 17
sz.FindByteset(haystack, "aeiou") // 2
sz.Count(haystack, "o", false)    // 2
```

## Hashing and Checksums

A fast 64-bit additive checksum and a seeded 64-bit non-cryptographic hash:

```go
func Bytesum(str string) uint64
func Hash(str string, seed uint64) uint64
```

Call either on a string, passing the hash a seed of your choice:

```go
sum := sz.Bytesum("hello")
h := sz.Hash("hello", 42)
```

For incremental hashing, `Hasher` implements `hash.Hash64` and `io.Writer`:

```go
func NewHasher(seed uint64) *Hasher
func (h *Hasher) Write(p []byte) (n int, err error)
func (h *Hasher) Sum(b []byte) []byte
func (h *Hasher) Sum64() uint64
func (h *Hasher) Reset()
func (h *Hasher) Size() int
func (h *Hasher) BlockSize() int
```

`Sum64` returns the current digest without consuming the state.
Create a `Hasher` with `NewHasher(seed)`; its zero value is not ready to use.

```go
h := sz.NewHasher(0)
h.Write([]byte("hello "))
h.Write([]byte("world"))
digest := h.Sum64()
```

### SHA-256

A cryptographic SHA-256 is available both as a one-shot and as a streaming hasher implementing `hash.Hash` and `io.Writer`:

```go
func SHA256Hash(data []byte) [32]byte

func NewSHA256() *SHA256
func (h *SHA256) Write(p []byte) (n int, err error)
func (h *SHA256) Sum(b []byte) []byte
func (h *SHA256) Digest() [32]byte
func (h *SHA256) Hexdigest() string
func (h *SHA256) Reset()
func (h *SHA256) Size() int
func (h *SHA256) BlockSize() int
```

`Digest` returns the raw 32-byte hash and `Hexdigest` returns its lowercase hex string, both without consuming the state.
Create a `SHA256` with `NewSHA256()`; its zero value is not ready to use.

```go
sum := sz.SHA256Hash([]byte("hello"))

h := sz.NewSHA256()
h.Write([]byte("hello"))
fmt.Println(h.Hexdigest())
```

## Case Folding and Normalization

The binding exposes codepoint counting, Unicode normalization, and full case folding over UTF-8 bytes.
Counts are scalar values, not bytes; normalization covers all four forms (`NFC`, `NFD`, `NFKC`, `NFKD`).

```go
sz.UTF8Count("你好世界")    // 4 codepoints
sz.UTF8Count("Hello🌍")     // 6 — the astral emoji is one scalar

composed, _ := sz.UTF8Normalize("é", sz.NFC)   // "e" + U+0301 → precomposed "é"
compatible, _ := sz.UTF8Normalize("ﬁ", sz.NFKC) // ligature "ﬁ" → "fi"
```

### Case Folding

These helpers apply full Unicode case folding.
Each takes a `validate` flag; when set, inputs are checked and `StatusInvalidUTF8` is returned for malformed UTF-8.

```go
func UTF8UncasedFold(str string, validate bool) (string, error)
func UTF8UncasedSearch(haystack, needle string, validate bool) (offset int64, length int64, err error)
```

`UTF8UncasedFold` returns the case-folded string; folding may expand the output, so `"ß"` becomes `"ss"`.
`UTF8UncasedSearch` returns the byte `offset` and matched byte `length` of the first uncased match, or `offset == -1` when no match is found; an empty needle returns `0, 0`.

```go
folded, _ := sz.UTF8UncasedFold("Straße", false) // "strasse"
idx, length, _ := sz.UTF8UncasedSearch("Hello WÖRLD", "wörld", false)
// idx == 6, length == 6
```

For repeated searches with the same needle, `UTF8UncasedNeedle` prepares it once, over its own copy of the bytes.
It is safe for concurrent use, since searches only read it.

```go
type UTF8UncasedNeedle struct { /* ... */ }

func NewUTF8UncasedNeedle(needle string, validate bool) (*UTF8UncasedNeedle, error)
func (n *UTF8UncasedNeedle) SearchIn(haystack string, validate bool) (offset int64, length int64, err error)
```

Prepare the needle once, then search any number of haystacks with it:

```go
needle, _ := sz.NewUTF8UncasedNeedle("wörld", false)
idx, length, _ := needle.SearchIn("Hello WÖRLD", false)
```
