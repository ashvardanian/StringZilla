/**
 *  @file include/stringzilla/hash/neon.h
 *  @author Ash Vardanian
 *  @date December 1, 2024
 *  @brief NEON backend for string hashing and checksums.
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_NEON_H_
#define STRINGZILLA_HASH_NEON_H_

#include "stringzilla/types.h" // `sz_u64_t`

#if STRINGZILLA_ARCH_ARM64_
#if STRINGZILLA_ARCH_ARM64_NEON_

#include "stringzilla/hash/serial.h" // `sz_hash_serial`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+simd")
#endif

STRINGZILLA_INLINE sz_u64_t sz_bytesum_neon_(sz_cptr_t text, sz_size_t length) {
    uint64x2_t sum_u64x2 = vdupq_n_u64(0);

    // Process 16 bytes (128 bits) at a time
    for (; length >= 16; text += 16, length -= 16) {
        uint8x16_t block_u8x16 = vld1q_u8((sz_u8_t const *)text);        // Load 16 bytes
        uint16x8_t pairwise_sum_u16x8 = vpaddlq_u8(block_u8x16);         // Pairwise add lower and upper 8 bits
        uint32x4_t pairwise_sum_u32x4 = vpaddlq_u16(pairwise_sum_u16x8); // Pairwise add 16-bit results
        uint64x2_t pairwise_sum_u64x2 = vpaddlq_u32(pairwise_sum_u32x4); // Pairwise add 32-bit results
        sum_u64x2 = vaddq_u64(sum_u64x2, pairwise_sum_u64x2);            // Accumulate the sum
    }

    // Final reduction of `sum_u64x2` to a single scalar
    sz_u64_t sum = vaddvq_u64(sum_u64x2);
    while (length--) sum += *(sz_u8_t const *)text++; // Same as the scalar version
    return sum;
}

#if STRINGZILLA_TARGET_NEON
#if STRINGZILLA_FAMILY_HASH

STRINGZILLA_API sz_status_t sz_bytesum_neon(sz_cptr_t text, sz_size_t length, sz_u64_t *checksum, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *checksum = sz_bytesum_neon_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_NEON

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ARM64_NEON_
#endif // STRINGZILLA_ARCH_ARM64_

#endif // STRINGZILLA_HASH_NEON_H_
