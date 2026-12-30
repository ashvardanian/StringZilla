// Byte sums and seeded 64-bit hashes, one-shot and streaming, over the dispatched sz_hash family.
//
// File: golang/hash.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz

// #include <stringzilla/stringzilla.h>
import "C"
import (
	"hash"
	"unsafe"
)

// Bytesum computes a simple 64-bit checksum by summing bytes.
func Bytesum(text string) uint64 {
	textPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	textLen := C.sz_size_t(len(text))
	var checksum C.sz_u64_t
	check(C.sz_bytesum_best(textPtr, textLen, &checksum, C.sz_cap_cpus_k, nil))
	return uint64(checksum)
}

// Hash computes a 64-bit non-cryptographic hash with a seed.
func Hash(text string, seed uint64) uint64 {
	textPtr := (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	textLen := C.sz_size_t(len(text))
	var digest C.sz_u64_t
	check(C.sz_hash_best(textPtr, textLen, (C.sz_u64_t)(seed), &digest, C.sz_cap_cpus_k, nil))
	return uint64(digest)
}

// Hasher is a streaming 64-bit non-cryptographic hasher that implements hash.Hash64 and io.Writer.
// Create one with [NewHasher]; the zero value is not ready to use.
type Hasher struct {
	state C.sz_hash_state_t
	seed  uint64
}

// Compile-time interface checks
var _ hash.Hash64 = (*Hasher)(nil)

// NewHasher creates a new streaming hasher with the given seed.
func NewHasher(seed uint64) *Hasher {
	h := &Hasher{seed: seed}
	h.Reset()
	return h
}

// Write adds data to the streaming hasher. Implements io.Writer.
func (h *Hasher) Write(p []byte) (n int, err error) {
	if len(p) > 0 {
		if err := statusError(C.sz_hash_state_update_best(&h.state, (*C.char)(unsafe.Pointer(&p[0])),
			C.sz_size_t(len(p)), C.sz_cap_cpus_k, nil)); err != nil {
			return 0, err
		}
	}
	return len(p), nil
}

// Sum appends the current hash to b and returns the resulting slice.
// It does not change the underlying hash state. Implements hash.Hash.
func (h *Hasher) Sum(b []byte) []byte {
	digest := h.Sum64()
	return append(b,
		byte(digest>>56), byte(digest>>48), byte(digest>>40), byte(digest>>32),
		byte(digest>>24), byte(digest>>16), byte(digest>>8), byte(digest))
}

// Reset resets the hasher to its initial state. Implements hash.Hash.
func (h *Hasher) Reset() {
	check(C.sz_hash_state_init_best(&h.state, (C.sz_u64_t)(h.seed), C.sz_cap_cpus_k, nil))
}

// Size returns the number of bytes Sum will return. Implements hash.Hash.
func (h *Hasher) Size() int {
	return 8
}

// BlockSize returns the hash's underlying block size. Implements hash.Hash.
func (h *Hasher) BlockSize() int {
	return 1 // No specific block size for this hash
}

// Sum64 returns the current 64-bit hash without consuming the state. Implements hash.Hash64.
func (h *Hasher) Sum64() uint64 {
	var digest C.sz_u64_t
	check(C.sz_hash_state_digest_best(&h.state, &digest, C.sz_cap_cpus_k, nil))
	return uint64(digest)
}
