// Substring and byte-set search over Go strings, backed by the dispatched sz_find family.
//
// File: golang/find.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz

// #include <stringzilla/stringzilla.h>
import "C"
import "unsafe"

// Contains reports whether `needle` is within `haystack`.
// https://pkg.go.dev/strings#Contains
func Contains(haystack string, needle string) bool {
	if len(needle) == 0 {
		return true
	}
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := len(haystack)
	needlePtr := (*C.char)(unsafe.Pointer(unsafe.StringData(needle)))
	needleLen := len(needle)
	var matchPtr C.sz_cptr_t
	check(C.sz_find_best(haystackPtr, C.sz_size_t(haystackLen), needlePtr, C.sz_size_t(needleLen), &matchPtr,
		C.sz_cap_cpus_k, nil))
	return matchPtr != nil
}

// Find returns the index of the first instance of `needle` in `haystack`, or -1 if `needle`
// is not present.
// https://pkg.go.dev/strings#Index
func Find(haystack string, needle string) int64 {
	needleLen := len(needle)
	if needleLen == 0 {
		return 0
	}
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := len(haystack)
	needlePtr := (*C.char)(unsafe.Pointer(unsafe.StringData(needle)))
	var matchPtr C.sz_cptr_t
	check(C.sz_find_best(haystackPtr, C.sz_size_t(haystackLen), needlePtr, C.sz_size_t(needleLen), &matchPtr,
		C.sz_cap_cpus_k, nil))
	return offsetFrom(haystackPtr, matchPtr)
}

// RFind returns the index of the last instance of `needle` in `haystack`, or -1 if `needle`
// is not present.
// https://pkg.go.dev/strings#LastIndex
func RFind(haystack string, needle string) int64 {
	needleLen := len(needle)
	haystackLen := int64(len(haystack))
	if needleLen == 0 {
		return haystackLen
	}
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	needlePtr := (*C.char)(unsafe.Pointer(unsafe.StringData(needle)))
	var matchPtr C.sz_cptr_t
	check(C.sz_rfind_best(haystackPtr, C.sz_size_t(haystackLen), needlePtr, C.sz_size_t(needleLen), &matchPtr,
		C.sz_cap_cpus_k, nil))
	return offsetFrom(haystackPtr, matchPtr)
}

// FindByte returns the index of the first instance of a byte in `haystack`, or -1 if a byte
// is not present.
// https://pkg.go.dev/strings#IndexByte
func FindByte(haystack string, needle byte) int64 {
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := len(haystack)
	needlePtr := (*C.char)(unsafe.Pointer(&needle))
	var matchPtr C.sz_cptr_t
	check(C.sz_find_byte_best(haystackPtr, C.sz_size_t(haystackLen), needlePtr, &matchPtr, C.sz_cap_cpus_k, nil))
	return offsetFrom(haystackPtr, matchPtr)
}

// RFindByte returns the index of the last instance of a byte in `haystack`, or -1 if a byte
// is not present.
// https://pkg.go.dev/strings#LastIndexByte
func RFindByte(haystack string, needle byte) int64 {
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := len(haystack)
	needlePtr := (*C.char)(unsafe.Pointer(&needle))
	var matchPtr C.sz_cptr_t
	check(C.sz_rfind_byte_best(haystackPtr, C.sz_size_t(haystackLen), needlePtr, &matchPtr, C.sz_cap_cpus_k, nil))
	return offsetFrom(haystackPtr, matchPtr)
}

// offsetFrom returns the byte offset of match from start, or -1 without a match.
func offsetFrom(start, match C.sz_cptr_t) int64 {
	if match == nil {
		return -1
	}
	return int64(uintptr(unsafe.Pointer(match)) - uintptr(unsafe.Pointer(start)))
}

// bytesetWords packs the bytes of `set` into an sz_byteset_t's four words, like sz_byteset_add_u8.
func bytesetWords(set string) (words [4]uint64) {
	for i := 0; i < len(set); i++ {
		words[set[i]>>6] |= 1 << (set[i] & 63)
	}
	return words
}

// FindByteset returns the index of the first instance of any byte from `byteset` in `haystack`, or
// -1 if none are present. Note: This is byte-set based (ASCII/bytes), not Unicode rune semantics
// like strings.IndexAny.
// https://pkg.go.dev/strings#IndexAny
func FindByteset(haystack string, byteset string) int64 {
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := len(haystack)
	set := bytesetWords(byteset)
	var matchPtr C.sz_cptr_t
	check(C.sz_find_byteset_best(haystackPtr, C.sz_size_t(haystackLen), (*C.sz_byteset_t)(unsafe.Pointer(&set)),
		&matchPtr, C.sz_cap_cpus_k, nil))
	return offsetFrom(haystackPtr, matchPtr)
}

// RFindByteset returns the index of the last instance of any byte from `byteset` in `haystack`, or
// -1 if none are present. Note: This is byte-set based (ASCII/bytes), not Unicode rune semantics
// like strings.LastIndexAny.
// https://pkg.go.dev/strings#LastIndexAny
func RFindByteset(haystack string, byteset string) int64 {
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := len(haystack)
	set := bytesetWords(byteset)
	var matchPtr C.sz_cptr_t
	check(C.sz_rfind_byteset_best(haystackPtr, C.sz_size_t(haystackLen), (*C.sz_byteset_t)(unsafe.Pointer(&set)),
		&matchPtr, C.sz_cap_cpus_k, nil))
	return offsetFrom(haystackPtr, matchPtr)
}

// Count returns the number of overlapping or non-overlapping instances of `needle` in `haystack`.
// If `needle` is an empty string, returns 1 + the length of the `haystack`.
// https://pkg.go.dev/strings#Count
func Count(haystack string, needle string, overlap bool) int64 {
	haystackPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	haystackLen := int64(len(haystack))
	needlePtr := (*C.char)(unsafe.Pointer(unsafe.StringData(needle)))
	needleLen := int64(len(needle))

	if needleLen == 0 {
		return 1 + haystackLen
	}
	if haystackLen == 0 || haystackLen < needleLen {
		return 0
	}

	step := needleLen
	if overlap {
		step = 1
	}
	count := int64(0)
	for haystackLen > 0 {
		var matchPtr C.sz_cptr_t
		check(C.sz_find_best(haystackPtr, C.sz_size_t(haystackLen), needlePtr, C.sz_size_t(needleLen), &matchPtr,
			C.sz_cap_cpus_k, nil))
		if matchPtr == nil {
			break
		}
		count += 1
		haystackLen -= step + offsetFrom(haystackPtr, matchPtr)
		haystackPtr = (*C.char)(unsafe.Add(unsafe.Pointer(matchPtr), step))
	}

	return count
}
