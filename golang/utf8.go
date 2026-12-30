// UTF-8 counting, normalization and uncased search over the dispatched sz_utf8 kernels.
//
// File: golang/utf8.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz

// #include <stdlib.h>
// #include <stringzilla/stringzilla.h>
import "C"
import (
	"errors"
	"runtime"
	"unsafe"
)

func isValidUTF8String(s string) bool {
	if len(s) == 0 {
		return true
	}
	return C.sz_utf8_find_malformed((*C.char)(unsafe.Pointer(unsafe.StringData(s))), C.sz_size_t(len(s))) == nil
}

// UTF8UncasedFold applies full Unicode case folding to a UTF-8 string.
// It can expand the output, as "ß" → "ss" does, so it allocates up to 3× the input byte size.
func UTF8UncasedFold(text string, validate bool) (string, error) {
	if len(text) == 0 {
		return "", nil
	}
	if validate && !isValidUTF8String(text) {
		return "", StatusInvalidUTF8
	}

	srcPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	srcLen := C.sz_size_t(len(text))
	dst := make([]byte, len(text)*3)
	var outLen C.sz_size_t
	if err := statusError(C.sz_utf8_uncased_fold_best(srcPtr, srcLen, (*C.char)(unsafe.Pointer(&dst[0])), &outLen,
		C.sz_cap_cpus_k, nil)); err != nil {
		return "", err
	}
	return string(dst[:outLen]), nil
}

// UTF8Count returns the number of Unicode codepoints in a UTF-8 string, SIMD-accelerated.
// It counts non-continuation bytes, the ones not matching the 10xxxxxx pattern, which agrees with
// utf8.RuneCount on well-formed UTF-8 but can differ on malformed input: for example, a run of
// lone continuation bytes counts as zero here, while utf8.RuneCount counts one per byte.
func UTF8Count(text string) int {
	if len(text) == 0 {
		return 0
	}
	textPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	var count C.sz_size_t
	check(C.sz_utf8_count_best(textPtr, C.sz_size_t(len(text)), &count, C.sz_cap_cpus_k, nil))
	return int(count)
}

// NormalForm selects a Unicode normalization form for UTF8Normalize.
type NormalForm int

const (
	// NFD is canonical decomposition.
	NFD NormalForm = C.sz_normal_form_nfd_k
	// NFC is canonical decomposition followed by canonical composition.
	NFC NormalForm = C.sz_normal_form_nfc_k
	// NFKD is compatibility decomposition.
	NFKD NormalForm = C.sz_normal_form_nfkd_k
	// NFKC is compatibility decomposition followed by canonical composition.
	NFKC NormalForm = C.sz_normal_form_nfkc_k
)

// UTF8Normalize returns the string normalized to the requested Unicode form.
// Malformed bytes pass through unchanged. The destination is sized for the form's worst case.
func UTF8Normalize(text string, form NormalForm) (string, error) {
	if len(text) == 0 {
		return "", nil
	}
	srcPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	dst := make([]byte, C.sz_utf8_normalize_target_capacity(C.sz_size_t(len(text)), C.sz_normal_form_t(form)))
	var outLen C.sz_size_t
	if err := statusError(C.sz_utf8_normalize_best(srcPtr, C.sz_size_t(len(text)), C.sz_normal_form_t(form),
		(*C.char)(unsafe.Pointer(&dst[0])), &outLen, C.sz_cap_cpus_k, nil)); err != nil {
		return "", err
	}
	return string(dst[:outLen]), nil
}

// UTF8UncasedSearch finds the first uncased occurrence of `needle` in `haystack`
// using full Unicode case folding and returns byte offsets.
func UTF8UncasedSearch(haystack, needle string, validate bool) (offset int64, length int64, err error) {
	if validate {
		if !isValidUTF8String(haystack) || !isValidUTF8String(needle) {
			return -1, 0, StatusInvalidUTF8
		}
	}

	// The prepared needle points into `needle`, and cgo only passes Go pointers that are pinned.
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(unsafe.StringData(needle))
	var prepared C.sz_utf8_uncased_needle_t
	if err := statusError(C.sz_utf8_uncased_needle_init_best((*C.char)(unsafe.Pointer(unsafe.StringData(needle))),
		C.sz_size_t(len(needle)), &prepared, C.sz_cap_cpus_k, nil)); err != nil {
		return -1, 0, err
	}
	return searchPreparedNeedle(haystack, &prepared)
}

// UTF8UncasedNeedle is a needle prepared once for repeated uncased UTF-8 searches.
// It is safe for concurrent use, as searches only read it.
type UTF8UncasedNeedle struct {
	prepared C.sz_utf8_uncased_needle_t
}

// NewUTF8UncasedNeedle prepares a reusable uncased needle over its own copy of it.
// If validate is true, the needle is validated as UTF-8.
func NewUTF8UncasedNeedle(needle string, validate bool) (*UTF8UncasedNeedle, error) {
	if validate && !isValidUTF8String(needle) {
		return nil, StatusInvalidUTF8
	}
	// The prepared needle points at its bytes, so they live in C memory, which cgo never checks.
	bytes := C.CString(needle)
	n := &UTF8UncasedNeedle{}
	if err := statusError(C.sz_utf8_uncased_needle_init_best(bytes, C.sz_size_t(len(needle)), &n.prepared,
		C.sz_cap_cpus_k, nil)); err != nil {
		C.free(unsafe.Pointer(bytes))
		return nil, err
	}
	runtime.AddCleanup(n, func(bytes *C.char) { C.free(unsafe.Pointer(bytes)) }, bytes)
	return n, nil
}

// SearchIn searches for the prepared needle in haystack and returns byte offsets.
func (n *UTF8UncasedNeedle) SearchIn(haystack string, validate bool) (offset int64, length int64, err error) {
	if n == nil {
		return -1, 0, errors.New("nil UTF8UncasedNeedle")
	}
	if validate && !isValidUTF8String(haystack) {
		return -1, 0, StatusInvalidUTF8
	}
	return searchPreparedNeedle(haystack, &n.prepared)
}

// searchPreparedNeedle finds a prepared needle in haystack, returning byte offsets like SearchIn.
func searchPreparedNeedle(haystack string, needle *C.sz_utf8_uncased_needle_t) (offset int64, length int64, err error) {
	// An empty haystack may have no data pointer to report the empty needle's match against.
	if needle.length == 0 {
		return 0, 0, nil
	}
	hPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(haystack)))
	var matchPtr C.sz_cptr_t
	var matchLen C.sz_size_t
	if err := statusError(C.sz_utf8_uncased_search_best(hPtr, C.sz_size_t(len(haystack)), needle, &matchPtr,
		&matchLen, C.sz_cap_cpus_k, nil)); err != nil {
		return -1, 0, err
	}
	if matchPtr == nil {
		return -1, 0, nil
	}
	return offsetFrom(hPtr, matchPtr), int64(matchLen), nil
}
