// SHA-256 digests, one-shot and streaming, backed by the dispatched sz_sha256 state.
//
// File: golang/sha256.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz

// #include <stringzilla/stringzilla.h>
import "C"
import (
	"fmt"
	"io"
	"unsafe"
)

// SHA256Hash computes the SHA-256 cryptographic hash of the input data.
func SHA256Hash(data []byte) [32]byte {
	var state C.sz_sha256_state_t
	check(C.sz_sha256_state_init_best(&state, C.sz_cap_cpus_k, nil))
	if len(data) > 0 {
		check(C.sz_sha256_state_update_best(&state, (*C.char)(unsafe.Pointer(&data[0])), C.sz_size_t(len(data)),
			C.sz_cap_cpus_k, nil))
	}
	var digest [32]byte
	check(C.sz_sha256_state_digest_best(&state, (*C.uchar)(unsafe.Pointer(&digest[0])), C.sz_cap_cpus_k, nil))
	return digest
}

// SHA256 is a streaming SHA-256 hasher that implements hash.Hash and io.Writer.
// Create one with [NewSHA256]; the zero value is not ready to use.
type SHA256 struct {
	state C.sz_sha256_state_t
}

// Compile-time interface checks
var _ io.Writer = (*SHA256)(nil)

// NewSHA256 creates a new streaming SHA-256 hasher.
func NewSHA256() *SHA256 {
	h := &SHA256{}
	h.Reset()
	return h
}

// Write adds data to the streaming SHA-256 hasher. Implements io.Writer.
func (h *SHA256) Write(p []byte) (n int, err error) {
	if len(p) > 0 {
		if err := statusError(C.sz_sha256_state_update_best(&h.state, (*C.char)(unsafe.Pointer(&p[0])),
			C.sz_size_t(len(p)), C.sz_cap_cpus_k, nil)); err != nil {
			return 0, err
		}
	}
	return len(p), nil
}

// Sum appends the current hash to b and returns the resulting slice.
// It does not change the underlying hash state. Implements hash.Hash.
func (h *SHA256) Sum(b []byte) []byte {
	digest := h.Digest()
	return append(b, digest[:]...)
}

// Reset resets the hasher to its initial state. Implements hash.Hash.
func (h *SHA256) Reset() {
	check(C.sz_sha256_state_init_best(&h.state, C.sz_cap_cpus_k, nil))
}

// Size returns the number of bytes Sum will return. Implements hash.Hash.
func (h *SHA256) Size() int {
	return 32
}

// BlockSize returns the hash's underlying block size. Implements hash.Hash.
func (h *SHA256) BlockSize() int {
	return 64
}

// Digest returns the current SHA-256 hash as a 32-byte array without consuming the state.
// This is a convenience method in addition to the standard hash.Hash interface.
func (h *SHA256) Digest() [32]byte {
	var digest [32]byte
	check(C.sz_sha256_state_digest_best(&h.state, (*C.uchar)(unsafe.Pointer(&digest[0])), C.sz_cap_cpus_k, nil))
	return digest
}

// Hexdigest returns the current SHA-256 hash as a lowercase hexadecimal string.
// This is a convenience wrapper over [SHA256.Digest].
func (h *SHA256) Hexdigest() string {
	digest := h.Digest()
	return fmt.Sprintf("%x", digest)
}
