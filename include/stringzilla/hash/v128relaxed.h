/**
 *  @file include/stringzilla/hash/v128relaxed.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief WebAssembly relaxed-SIMD backend for hash (level above SIMD128).
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_V128RELAXED_H_
#define STRINGZILLA_HASH_V128RELAXED_H_

#include "stringzilla/types.h" // `sz_u128_vec_t`

#if STRINGZILLA_ARCH_WASM_
#if STRINGZILLA_ARCH_WASM_V128RELAXED_

#include "stringzilla/hash/serial.h" // `sz_hash_state_aligned_t`
#include "stringzilla/hash/v128.h"   // `sz_align_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  @c sz_bytesum_v128relaxed uses the relaxed integer dot-product
 *  `wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a, b, c)`: it forms pairwise products of @c a (signed
 *  i8) and @c b (i7, range 0..127), accumulating them in-lane into the i32x4 @c c. With @c b set to
 *  all-ones, the loop folds 16 raw bytes into a 4-lane i32 accumulator using a single relaxed-dot
 *  per block — no per-block widening/extadd chain like the baseline @c sz_bytesum_v128.
 *
 *  Correctness vs serial: the dot treats each byte as a SIGNED i8, so a byte `>= 128` contributes
 *  `byte - 256` instead of @c byte. We therefore count the bytes with bit 7 set (a u8 per-lane
 *  counter, flushed before it could overflow at 255 blocks) and add `256 *` that count back at the
 *  end. The i32 lane sum stays in range: with at most 255 blocks per flush each lane folds 255*2
 *  signed bytes in `[-128, 127]`, i.e. |lane| ≤ 510 × 128 < 2³¹. The result is byte-for-byte
 *  identical to @c sz_bytesum_serial.
 *
 *  Runtime caveat: some engines (node/wasmtime on x86) currently lower the i8 relaxed-dot through a
 *  multi-instruction sequence and may be SLOWER than the baseline @c extadd path; native
 *  relaxed-simd engines lower it to a single MAC and win. The level is exposed regardless;
 *  correctness is exact. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

STRINGZILLA_INLINE sz_u64_t sz_bytesum_v128relaxed_(sz_cptr_t text, sz_size_t length) {
    v128_t const ones_u8x16 = wasm_i8x16_splat(1);
    v128_t const bit7_u8x16 = wasm_i8x16_splat((sz_i8_t)0x80);

    sz_u128_vec_t dot32_vec, high8_vec, high64_vec;
    dot32_vec.v128 = wasm_u64x2_splat(0);  // 4x i32 signed running sum of byte values
    high64_vec.v128 = wasm_u64x2_splat(0); // 2x u64 count of bytes with bit 7 set

    sz_i64_t signed_sum = 0;

    while (length >= 16) {
        // A u8 lane can hold up to 255 high-bit hits before overflow, so flush every 255 blocks.
        sz_size_t blocks = length / 16;
        if (blocks > 255) blocks = 255;
        length -= blocks * 16;
        high8_vec.v128 = wasm_u64x2_splat(0); // 16x u8 per-lane high-bit counters
        for (sz_size_t block_index = 0; block_index < blocks; ++block_index, text += 16) {
            v128_t block_u8x16 = wasm_v128_load(text);
            // Signed in-lane MAC: dot32 += sum of (i8)byte over each pair, folded into 4 i32 lanes.
            dot32_vec.v128 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(block_u8x16, ones_u8x16, dot32_vec.v128);
            // Count bytes with bit 7 set: `eq(byte & 0x80, 0x80)` yields 0xFF (-1) per hit; subtract.
            v128_t high_u8x16 = wasm_i8x16_eq(wasm_v128_and(block_u8x16, bit7_u8x16), bit7_u8x16);
            high8_vec.v128 = wasm_i8x16_sub(high8_vec.v128, high_u8x16);
        }
        // Fold the 16x u8 high-bit counters into the 2x u64 accumulator via pairwise widenings.
        v128_t high16_u16x8 = wasm_u16x8_extadd_pairwise_u8x16(high8_vec.v128);
        v128_t high32_u32x4 = wasm_u32x4_extadd_pairwise_u16x8(high16_u16x8);
        high64_vec.v128 = wasm_i64x2_add( //
            high64_vec.v128,
            wasm_i64x2_add(wasm_u64x2_extend_low_u32x4(high32_u32x4), wasm_u64x2_extend_high_u32x4(high32_u32x4)));
    }

    // Reduce the 4x i32 signed lane sums.
    signed_sum += (sz_i64_t)dot32_vec.i32s[0] + dot32_vec.i32s[1] + dot32_vec.i32s[2] + dot32_vec.i32s[3];
    sz_u64_t high_count = high64_vec.u64s[0] + high64_vec.u64s[1];
    // Each byte >= 128 was undercounted by 256; add it back to recover the unsigned sum.
    sz_u64_t sum = (sz_u64_t)(signed_sum + (sz_i64_t)(high_count * 256));
    while (length--) sum += *(sz_u8_t const *)text++;
    return sum;
}

#if STRINGZILLA_TARGET_V128RELAXED

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_bytesum_v128relaxed(sz_cptr_t text, sz_size_t length, sz_u64_t *checksum,
                                                   sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *checksum = sz_bytesum_v128relaxed_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/*  The vpaes tower-field AES emulation is dominated by byte-table lookups, and every index it feeds
 *  to @c wasm_i8x16_swizzle is a nibble or otherwise in [0, 15], across the change-of-basis,
 *  affine, GF(2⁴) log/antilog, ShiftRows and column-rotate tables. The strict swizzle is therefore
 *  already in range, but engines must still emit the out-of-range clamp because they can't prove
 *  it; @c relaxed_swizzle drops that clamp. Indices being in range, the result is bit-identical to
 *  the strict path and hence to @c sz_emulate_aesenc_si128_serial_, so these relaxed kernels match
 *  the serial reference exactly. */
#pragma region Hash with relaxed SIMD AES

/** The @c relaxed_swizzle counterpart of @c sz_aes_linear_v128_. */
STRINGZILLA_INLINE v128_t sz_aes_linear_v128relaxed_(v128_t low_table_u8x16, v128_t high_table_u8x16, v128_t x_u8x16) {
    v128_t low_nibbles_u8x16 = wasm_v128_and(x_u8x16, wasm_i8x16_splat((sz_i8_t)0x0F));
    v128_t high_nibbles_u8x16 = wasm_u8x16_shr(x_u8x16, 4);
    return wasm_v128_xor(wasm_i8x16_relaxed_swizzle(low_table_u8x16, low_nibbles_u8x16),
                         wasm_i8x16_relaxed_swizzle(high_table_u8x16, high_nibbles_u8x16));
}

/** The @c relaxed_swizzle counterpart of @c sz_aes_gf4_mul_v128_. */
STRINGZILLA_INLINE v128_t sz_aes_gf4_mul_v128relaxed_(v128_t a_u8x16, v128_t b_u8x16) {
    static sz_align_(16) sz_u8_t const log_table[16] = {0x00, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a,
                                                        0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c};
    static sz_align_(16) sz_u8_t const exp_lo_table[16] = {0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b,
                                                           0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x01};
    static sz_align_(16) sz_u8_t const exp_hi_table[16] = {0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05,
                                                           0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00, 0x00};
    v128_t log_u8x16 = wasm_v128_load(log_table);
    v128_t exp_lo_u8x16 = wasm_v128_load(exp_lo_table);
    v128_t exp_hi_u8x16 = wasm_v128_load(exp_hi_table);
    v128_t zero_u8x16 = wasm_i8x16_splat(0);

    // `a` and `b` are GF(2⁴) values in [0, 15], so the two `log` lookups are in range → relaxed.
    v128_t sum_u8x16 = wasm_i8x16_add(wasm_i8x16_relaxed_swizzle(log_u8x16, a_u8x16),
                                      wasm_i8x16_relaxed_swizzle(log_u8x16, b_u8x16));
    // `sum` ranges over 0..28 and the antilog split deliberately relies on strict out-of-range
    // zeroing (low table for 0..15, high table fed `sum - 16` for 16..28), so both of these must
    // stay strict, not relaxed, swizzles.
    v128_t product_u8x16 = wasm_v128_xor(
        wasm_i8x16_swizzle(exp_lo_u8x16, sum_u8x16),
        wasm_i8x16_swizzle(exp_hi_u8x16, wasm_i8x16_sub(sum_u8x16, wasm_i8x16_splat(16))));
    v128_t any_zero_u8x16 = wasm_v128_or(wasm_i8x16_eq(a_u8x16, zero_u8x16), wasm_i8x16_eq(b_u8x16, zero_u8x16));
    return wasm_v128_andnot(product_u8x16, any_zero_u8x16);
}

/** The @c relaxed_swizzle counterpart of @c sz_emulate_aesenc_v128_, bit-exact with serial. */
STRINGZILLA_INLINE sz_u128_vec_t sz_emulate_aesenc_v128relaxed_(sz_u128_vec_t state_vec, sz_u128_vec_t round_key_vec) {
    static sz_align_(16) sz_u8_t const fwd_lo[16] = {0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67,
                                                     0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b};
    static sz_align_(16) sz_u8_t const fwd_hi[16] = {0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd,
                                                     0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38};
    static sz_align_(16) sz_u8_t const inv_lo[16] = {0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd,
                                                     0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1, 0xec, 0xed};
    static sz_align_(16) sz_u8_t const inv_hi[16] = {0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18,
                                                     0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1, 0x61, 0xc3};
    static sz_align_(16) sz_u8_t const aff_lo[16] = {0x63, 0x7c, 0x5d, 0x42, 0x1f, 0x00, 0x21, 0x3e,
                                                     0x9b, 0x84, 0xa5, 0xba, 0xe7, 0xf8, 0xd9, 0xc6};
    static sz_align_(16) sz_u8_t const aff_hi[16] = {0x00, 0xf1, 0xe3, 0x12, 0xc7, 0x36, 0x24, 0xd5,
                                                     0x8f, 0x7e, 0x6c, 0x9d, 0x48, 0xb9, 0xab, 0x5a};
    static sz_align_(16) sz_u8_t const gf4_inv[16] = {0x00, 0x01, 0x09, 0x0e, 0x0d, 0x0b, 0x07, 0x06,
                                                      0x0f, 0x02, 0x0c, 0x05, 0x0a, 0x04, 0x03, 0x08};
    static sz_align_(16) sz_u8_t const gf4_sqr[16] = {0x00, 0x01, 0x04, 0x05, 0x03, 0x02, 0x07, 0x06,
                                                      0x0c, 0x0d, 0x08, 0x09, 0x0f, 0x0e, 0x0b, 0x0a};
    static sz_align_(16) sz_u8_t const gf4_sqr_n[16] = {0x00, 0x08, 0x06, 0x0e, 0x0b, 0x03, 0x0d, 0x05,
                                                        0x0a, 0x02, 0x0c, 0x04, 0x01, 0x09, 0x07, 0x0f};
    static sz_align_(16) sz_u8_t const shift_rows[16] = {0x00, 0x05, 0x0a, 0x0f, 0x04, 0x09, 0x0e, 0x03,
                                                         0x08, 0x0d, 0x02, 0x07, 0x0c, 0x01, 0x06, 0x0b};
    static sz_align_(16) sz_u8_t const next_col[16] = {0x01, 0x02, 0x03, 0x00, 0x05, 0x06, 0x07, 0x04,
                                                       0x09, 0x0a, 0x0b, 0x08, 0x0d, 0x0e, 0x0f, 0x0c};

    v128_t state_u8x16 = state_vec.v128;
    v128_t low_nibble_mask_u8x16 = wasm_i8x16_splat((sz_i8_t)0x0F);

    v128_t mapped_u8x16 = sz_aes_linear_v128relaxed_(wasm_v128_load(fwd_lo), wasm_v128_load(fwd_hi), state_u8x16);
    v128_t high_nibble_u8x16 = wasm_u8x16_shr(mapped_u8x16, 4);
    v128_t low_nibble_u8x16 = wasm_v128_and(mapped_u8x16, low_nibble_mask_u8x16);

    v128_t high_sqr_n_u8x16 = wasm_i8x16_relaxed_swizzle(wasm_v128_load(gf4_sqr_n), high_nibble_u8x16);
    v128_t high_low_product_u8x16 = sz_aes_gf4_mul_v128relaxed_(high_nibble_u8x16, low_nibble_u8x16);
    v128_t low_sqr_u8x16 = wasm_i8x16_relaxed_swizzle(wasm_v128_load(gf4_sqr), low_nibble_u8x16);
    v128_t d_u8x16 = wasm_v128_xor(wasm_v128_xor(high_sqr_n_u8x16, high_low_product_u8x16), low_sqr_u8x16);
    v128_t d_inv_u8x16 = wasm_i8x16_relaxed_swizzle(wasm_v128_load(gf4_inv), d_u8x16);

    v128_t high_inverse_u8x16 = sz_aes_gf4_mul_v128relaxed_(high_nibble_u8x16, d_inv_u8x16);
    v128_t low_inverse_u8x16 = sz_aes_gf4_mul_v128relaxed_(wasm_v128_xor(high_nibble_u8x16, low_nibble_u8x16),
                                                           d_inv_u8x16);
    v128_t inverted_u8x16 = wasm_v128_or(wasm_i8x16_shl(high_inverse_u8x16, 4), low_inverse_u8x16);

    v128_t back_u8x16 = sz_aes_linear_v128relaxed_(wasm_v128_load(inv_lo), wasm_v128_load(inv_hi), inverted_u8x16);
    v128_t subbed_u8x16 = sz_aes_linear_v128relaxed_(wasm_v128_load(aff_lo), wasm_v128_load(aff_hi), back_u8x16);

    v128_t shifted_u8x16 = wasm_i8x16_relaxed_swizzle(subbed_u8x16, wasm_v128_load(shift_rows));

    v128_t col_table_u8x16 = wasm_v128_load(next_col);
    v128_t col1_u8x16 = wasm_i8x16_relaxed_swizzle(shifted_u8x16, col_table_u8x16);
    v128_t col2_u8x16 = wasm_i8x16_relaxed_swizzle(col1_u8x16, col_table_u8x16);
    v128_t col3_u8x16 = wasm_i8x16_relaxed_swizzle(col2_u8x16, col_table_u8x16);
    v128_t row_xor_u8x16 = wasm_v128_xor(wasm_v128_xor(shifted_u8x16, col1_u8x16),
                                         wasm_v128_xor(col2_u8x16, col3_u8x16));

    v128_t diff_u8x16 = wasm_v128_xor(shifted_u8x16, col1_u8x16);
    v128_t need_reduce_u8x16 = wasm_i8x16_shr(diff_u8x16, 7);
    v128_t reduce_u8x16 = wasm_v128_and(need_reduce_u8x16, wasm_i8x16_splat((sz_i8_t)0x1B));
    v128_t xtime_u8x16 = wasm_v128_xor(wasm_i8x16_shl(diff_u8x16, 1), reduce_u8x16);

    v128_t mixed_u8x16 = wasm_v128_xor(wasm_v128_xor(shifted_u8x16, row_xor_u8x16), xtime_u8x16);

    sz_u128_vec_t result_vec;
    result_vec.v128 = wasm_v128_xor(mixed_u8x16, round_key_vec.v128);
    return result_vec;
}

/** The @c relaxed_swizzle counterpart of @c sz_emulate_shuffle_epi8_v128_, indices in [0, 15]. */
STRINGZILLA_INLINE sz_u128_vec_t sz_emulate_shuffle_epi8_v128relaxed_(sz_u128_vec_t state_vec, v128_t order_u8x16) {
    sz_u128_vec_t result_vec;
    result_vec.v128 = wasm_i8x16_relaxed_swizzle(state_vec.v128, order_u8x16);
    return result_vec;
}

STRINGZILLA_INLINE void sz_hash_state_short_update_v128relaxed_(sz_hash_state_aligned_for_short_t *state,
                                                                sz_u128_vec_t block_vec) {
    v128_t shuffle_u8x16 = wasm_v128_load(sz_hash_u8x16x4_shuffle_());
    state->aes = sz_emulate_aesenc_v128relaxed_(state->aes, block_vec);
    state->sum = sz_emulate_shuffle_epi8_v128relaxed_(state->sum, shuffle_u8x16);
    state->sum.v128 = wasm_i64x2_add(state->sum.v128, block_vec.v128);
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_short_finalize_v128relaxed_(sz_hash_state_aligned_for_short_t const *state,
                                                                      sz_size_t length) {
    sz_u128_vec_t key_with_length_vec = state->key;
    key_with_length_vec.u64s[0] += length;
    sz_u128_vec_t mixed_vec = sz_emulate_aesenc_v128relaxed_(state->sum, state->aes);
    sz_u128_vec_t mixed_in_register_vec = sz_emulate_aesenc_v128relaxed_(
        sz_emulate_aesenc_v128relaxed_(mixed_vec, key_with_length_vec), mixed_vec);
    return mixed_in_register_vec.u64s[0];
}

/** Loads the packed public state into the aligned internal twin (4x @c wasm_v128_load
 *  per 64-byte field). */
STRINGZILLA_INLINE sz_hash_state_aligned_t sz_hash_state_load_v128relaxed_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state;
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_size_t const offset = lane_index * 16;
        state.aes.u128s[lane_index].v128 = wasm_v128_load(packed->aes + offset);
        state.sum.u128s[lane_index].v128 = wasm_v128_load(packed->sum + offset);
        state.ins.u128s[lane_index].v128 = wasm_v128_load(packed->ins + offset);
    }
    state.key.v128 = wasm_v128_load(packed->key);
    state.ins_length = packed->ins_length;
    return state;
}

/** Stores the aligned internal twin back into the packed public state. */
STRINGZILLA_INLINE void sz_hash_state_store_v128relaxed_(sz_hash_state_t *packed,
                                                         sz_hash_state_aligned_t const *state) {
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_size_t const offset = lane_index * 16;
        wasm_v128_store(packed->aes + offset, state->aes.u128s[lane_index].v128);
        wasm_v128_store(packed->sum + offset, state->sum.u128s[lane_index].v128);
        wasm_v128_store(packed->ins + offset, state->ins.u128s[lane_index].v128);
    }
    wasm_v128_store(packed->key, state->key.v128);
    packed->ins_length = state->ins_length;
}

STRINGZILLA_INLINE void sz_hash_state_absorb_v128relaxed_(sz_hash_state_aligned_t *state) {
    v128_t shuffle_u8x16 = wasm_v128_load(sz_hash_u8x16x4_shuffle_());
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_u128_vec_t ins_vec = state->ins.u128s[lane_index];
        state->aes.u128s[lane_index] = sz_emulate_aesenc_v128relaxed_(state->aes.u128s[lane_index], ins_vec);
        state->sum.u128s[lane_index] = sz_emulate_shuffle_epi8_v128relaxed_(state->sum.u128s[lane_index],
                                                                            shuffle_u8x16);
        state->sum.u128s[lane_index].v128 = wasm_i64x2_add(state->sum.u128s[lane_index].v128, ins_vec.v128);
    }
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_finalize_v128relaxed_(sz_hash_state_aligned_t state) {
    v128_t shuffle_u8x16 = wasm_v128_load(sz_hash_u8x16x4_shuffle_());
    sz_u128_vec_t key_with_length_vec;
    key_with_length_vec.u64s[0] = state.key.u64s[0] + state.ins_length;
    key_with_length_vec.u64s[1] = state.key.u64s[1];

    sz_u128_vec_t ins0_vec = state.ins.u128s[0], ins1_vec = state.ins.u128s[1];
    sz_u128_vec_t ins2_vec = state.ins.u128s[2], ins3_vec = state.ins.u128s[3];

    // Fold the deferred final block (still buffered in `ins` - a full 64 bytes or a zero-padded tail) into each
    // lane. Folding the last block here, rather than in `update`, lets both one-shot `sz_hash` and the streaming
    // digest defer it and share this single finalization with no state copy.
    sz_u128_vec_t aes0_vec = sz_emulate_aesenc_v128relaxed_(state.aes.u128s[0], ins0_vec);
    sz_u128_vec_t aes1_vec = sz_emulate_aesenc_v128relaxed_(state.aes.u128s[1], ins1_vec);
    sz_u128_vec_t aes2_vec = sz_emulate_aesenc_v128relaxed_(state.aes.u128s[2], ins2_vec);
    sz_u128_vec_t aes3_vec = sz_emulate_aesenc_v128relaxed_(state.aes.u128s[3], ins3_vec);
    sz_u128_vec_t sum0_vec = sz_emulate_shuffle_epi8_v128relaxed_(state.sum.u128s[0], shuffle_u8x16);
    sz_u128_vec_t sum1_vec = sz_emulate_shuffle_epi8_v128relaxed_(state.sum.u128s[1], shuffle_u8x16);
    sz_u128_vec_t sum2_vec = sz_emulate_shuffle_epi8_v128relaxed_(state.sum.u128s[2], shuffle_u8x16);
    sz_u128_vec_t sum3_vec = sz_emulate_shuffle_epi8_v128relaxed_(state.sum.u128s[3], shuffle_u8x16);
    sum0_vec.v128 = wasm_i64x2_add(sum0_vec.v128, ins0_vec.v128);
    sum1_vec.v128 = wasm_i64x2_add(sum1_vec.v128, ins1_vec.v128);
    sum2_vec.v128 = wasm_i64x2_add(sum2_vec.v128, ins2_vec.v128);
    sum3_vec.v128 = wasm_i64x2_add(sum3_vec.v128, ins3_vec.v128);

    sz_u128_vec_t mixed0_vec = sz_emulate_aesenc_v128relaxed_(sum0_vec, aes0_vec);
    sz_u128_vec_t mixed1_vec = sz_emulate_aesenc_v128relaxed_(sum1_vec, aes1_vec);
    sz_u128_vec_t mixed2_vec = sz_emulate_aesenc_v128relaxed_(sum2_vec, aes2_vec);
    sz_u128_vec_t mixed3_vec = sz_emulate_aesenc_v128relaxed_(sum3_vec, aes3_vec);

    sz_u128_vec_t mixed01_vec = sz_emulate_aesenc_v128relaxed_(mixed0_vec, mixed1_vec);
    sz_u128_vec_t mixed23_vec = sz_emulate_aesenc_v128relaxed_(mixed2_vec, mixed3_vec);
    sz_u128_vec_t mixed_vec = sz_emulate_aesenc_v128relaxed_(mixed01_vec, mixed23_vec);

    sz_u128_vec_t mixed_in_register_vec = sz_emulate_aesenc_v128relaxed_(
        sz_emulate_aesenc_v128relaxed_(mixed_vec, key_with_length_vec), mixed_vec);
    return mixed_in_register_vec.u64s[0];
}

STRINGZILLA_INLINE STRINGZILLA_NO_STACK_PROTECTOR_ sz_u64_t sz_hash_v128relaxed_(sz_cptr_t start, sz_size_t length,
                                                                                 sz_u64_t seed) {
    if (length <= 16) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data_vec;
        data_vec.v128 = sz_load_partial_v128_(start, length);
        sz_hash_state_short_update_v128relaxed_(&state, data_vec);
        return sz_hash_state_short_finalize_v128relaxed_(&state, length);
    }
    else if (length <= 32) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec;
        data0_vec.v128 = wasm_v128_load(start);
        data1_vec.v128 = wasm_v128_load(start + length - 16);
        sz_hash_shift_in_register_serial_(&data1_vec, (int)(32 - length));
        sz_hash_state_short_update_v128relaxed_(&state, data0_vec);
        sz_hash_state_short_update_v128relaxed_(&state, data1_vec);
        return sz_hash_state_short_finalize_v128relaxed_(&state, length);
    }
    else if (length <= 48) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec;
        data0_vec.v128 = wasm_v128_load(start);
        data1_vec.v128 = wasm_v128_load(start + 16);
        data2_vec.v128 = wasm_v128_load(start + length - 16);
        sz_hash_shift_in_register_serial_(&data2_vec, (int)(48 - length));
        sz_hash_state_short_update_v128relaxed_(&state, data0_vec);
        sz_hash_state_short_update_v128relaxed_(&state, data1_vec);
        sz_hash_state_short_update_v128relaxed_(&state, data2_vec);
        return sz_hash_state_short_finalize_v128relaxed_(&state, length);
    }
    else if (length <= 64) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec, data3_vec;
        data0_vec.v128 = wasm_v128_load(start);
        data1_vec.v128 = wasm_v128_load(start + 16);
        data2_vec.v128 = wasm_v128_load(start + 32);
        data3_vec.v128 = wasm_v128_load(start + length - 16);
        sz_hash_shift_in_register_serial_(&data3_vec, (int)(64 - length));
        sz_hash_state_short_update_v128relaxed_(&state, data0_vec);
        sz_hash_state_short_update_v128relaxed_(&state, data1_vec);
        sz_hash_state_short_update_v128relaxed_(&state, data2_vec);
        sz_hash_state_short_update_v128relaxed_(&state, data3_vec);
        return sz_hash_state_short_finalize_v128relaxed_(&state, length);
    }
    else {
        sz_align_(64) sz_hash_state_aligned_t state;
        sz_hash_state_init_serial_((sz_hash_state_t *)&state, seed);

        // Absorb every full 64-byte block except the last; the final block (a full 64 or a partial
        // tail) stays buffered in `ins` for `sz_hash_state_finalize_v128relaxed_` to fold - the
        // same deferral the streaming uses.
        for (; state.ins_length + 64 < length; state.ins_length += 64) {
            for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index)
                state.ins.u128s[lane_index].v128 = wasm_v128_load(start + state.ins_length + lane_index * 16);
            sz_hash_state_absorb_v128relaxed_(&state);
        }

        // Stage the final [ins_length, length) bytes (1..64) into a zero-padded buffer; finalize folds them.
        v128_t const zero_u64x2 = wasm_u64x2_splat(0);
        for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) state.ins.u128s[lane_index].v128 = zero_u64x2;
        sz_size_t const tail_length = length - state.ins_length;
        for (sz_size_t byte_index = 0; byte_index < tail_length; ++byte_index)
            state.ins.u8s[byte_index] = start[state.ins_length + byte_index];
        state.ins_length = length;
        return sz_hash_state_finalize_v128relaxed_(state);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API STRINGZILLA_NO_STACK_PROTECTOR_ sz_status_t sz_hash_v128relaxed(sz_cptr_t start, sz_size_t length,
                                                                                sz_u64_t seed, sz_u64_t *hash,
                                                                                sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_v128relaxed_(start, length, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_strings_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_u64_t seed, sz_u64_t *hashes,
                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Views arrive a block at a time, as an accessor costs one indirect call per batch.
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t row = 0; row != count; ++row) {
        if (row % sz_strings_block_views_k == 0 && order)
            sz_strings_get_(strings, order + row, sz_min_of_two(count - row, (sz_size_t)sz_strings_block_views_k),
                            views);
        if (row % sz_strings_block_views_k == 0 && !order) sz_strings_get_block_(strings, row, views);
        hashes[row] = sz_hash_v128relaxed_(views[row % sz_strings_block_views_k].start,
                                           views[row % sz_strings_block_views_k].length, seed);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_init_v128relaxed(sz_hash_state_t *state, sz_u64_t seed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_init_serial_(state, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_update_v128relaxed(sz_hash_state_t *packed, sz_cptr_t text, sz_size_t length,
                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Load the packed public state (any alignment) into an aligned twin once, buffer/absorb on it, then store back.
    sz_hash_state_aligned_t state = sz_hash_state_load_v128relaxed_(packed);

    // `ins` is exactly one 64-byte block (four v128 lanes), so buffering is just: track how many bytes it holds,
    // absorb it only once it becomes interior (more bytes arrive - the deferral `digest` needs to choose
    // minimal/full by total length), and append incoming bytes with a contiguous copy. The deferred trailing block
    // reads back as `ins_length % 64 == 0 && ins_length != 0`; treat that as `buffered == 64`. The copy touches
    // only `[buffered, buffered+take)`, and we re-zero `ins` after each absorb, so the high lanes stay zero-padded
    // for `finalize` to fold.
    v128_t const zero_u64x2 = wasm_u64x2_splat(0);
    sz_size_t buffered = state.ins_length % 64;
    if (buffered == 0 && state.ins_length) buffered = 64;
    while (length) {
        if (buffered == 64) { // the deferred block is now interior - absorb it and re-zero the buffer
            sz_hash_state_absorb_v128relaxed_(&state);
            for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) state.ins.u128s[lane_index].v128 = zero_u64x2;
            buffered = 0;
        }
        sz_size_t const take = sz_min_of_two(length, (sz_size_t)64 - buffered);
        for (sz_size_t byte_index = 0; byte_index < take; ++byte_index)
            state.ins.u8s[buffered + byte_index] = text[byte_index];
        buffered += take, text += take, length -= take, state.ins_length += take;
    }
    sz_hash_state_store_v128relaxed_(packed, &state);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE sz_u64_t sz_hash_state_digest_v128relaxed_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state = sz_hash_state_load_v128relaxed_(packed);
    sz_size_t length = state.ins_length;
    // Inputs longer than one block fold through the full four-lane state. The deferred final block is still
    // buffered in `ins`, and `sz_hash_state_finalize_v128relaxed_` folds it - so this is a plain, copy-free
    // finalize that reproduces one-shot `sz_hash` exactly. A length of exactly 64 uses the minimal path below.
    if (length > 64) return sz_hash_state_finalize_v128relaxed_(state);

    sz_hash_state_aligned_for_short_t minimal_state;
    minimal_state.key = state.key;
    minimal_state.aes = state.aes.u128s[0];
    minimal_state.sum = state.sum.u128s[0];
    if (length <= 16) {
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[0]);
        return sz_hash_state_short_finalize_v128relaxed_(&minimal_state, length);
    }
    else if (length <= 32) {
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[1]);
        return sz_hash_state_short_finalize_v128relaxed_(&minimal_state, length);
    }
    else if (length <= 48) {
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[2]);
        return sz_hash_state_short_finalize_v128relaxed_(&minimal_state, length);
    }
    else {
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[2]);
        sz_hash_state_short_update_v128relaxed_(&minimal_state, state.ins.u128s[3]);
        return sz_hash_state_short_finalize_v128relaxed_(&minimal_state, length);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_state_digest_v128relaxed(sz_hash_state_t const *packed, sz_u64_t *hash,
                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_state_digest_v128relaxed_(packed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_fill_random_v128relaxed(sz_ptr_t target, sz_size_t length, sz_u64_t nonce,
                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u64_t const *pi_constants = sz_hash_pi_constants_();
    sz_u128_vec_t input_vec, pi_vec, key_vec, generated_vec;
    for (sz_size_t lane_index = 0; length; ++lane_index) {
        input_vec.v128 = wasm_u64x2_splat(nonce + lane_index);
        pi_vec = ((sz_u128_vec_t const *)pi_constants)[lane_index % 4];
        key_vec.v128 = wasm_v128_xor(pi_vec.v128, wasm_u64x2_splat(nonce));
        generated_vec = sz_emulate_aesenc_v128relaxed_(input_vec, key_vec);
        if (length >= 16) { wasm_v128_store(target, generated_vec.v128), target += 16, length -= 16; }
        else { sz_store_partial_v128_(target, generated_vec.v128, length), length = 0; }
    }
    return sz_success_k;
}

/**
 *  @brief Replays prepared text-lanes through the relaxed-SIMD minimal AES state for a single seed.
 *  @return 64-bit hash, bit-identical to <tt>sz_hash_v128relaxed(text, length, seed)</tt>
 *      (hence to serial).
 */
STRINGZILLA_INLINE sz_u64_t sz_hash_multiseed_replay_v128relaxed_(sz_u512_vec_t const *text_lanes_vec,
                                                                  sz_size_t text_lanes_count, sz_size_t length,
                                                                  sz_u64_t seed) {
    sz_align_(16) sz_hash_state_aligned_for_short_t state;
    sz_hash_state_short_init_serial_(&state, seed);

    for (sz_size_t lane_index = 0; lane_index < text_lanes_count; ++lane_index)
        sz_hash_state_short_update_v128relaxed_(&state, text_lanes_vec->u128s[lane_index]);

    return sz_hash_state_short_finalize_v128relaxed_(&state, length);
}

STRINGZILLA_API sz_status_t sz_hash_multiseed_v128relaxed(sz_cptr_t text, sz_size_t length,             //
                                                          sz_u64_t const *seeds, sz_size_t seeds_count, //
                                                          sz_u64_t *hashes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (seeds_count == 0) return sz_success_k;
    if (seeds_count == 1) {
        hashes[0] = sz_hash_v128relaxed_(text, length, seeds[0]);
        return sz_success_k;
    }
    if (length <= 64) {
        sz_u512_vec_t text_lanes_vec;
        sz_size_t const text_lanes_count = sz_hash_multiseed_prepare_serial_(text, length, &text_lanes_vec);
        for (sz_size_t seed_index = 0; seed_index < seeds_count; ++seed_index)
            hashes[seed_index] = sz_hash_multiseed_replay_v128relaxed_(&text_lanes_vec, text_lanes_count, length,
                                                                       seeds[seed_index]);
    }
    else {
        for (sz_size_t seed_index = 0; seed_index < seeds_count; ++seed_index)
            hashes[seed_index] = sz_hash_v128relaxed_(text, length, seeds[seed_index]);
    }
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#pragma endregion Hash with relaxed SIMD AES

#endif // STRINGZILLA_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_WASM_V128RELAXED_
#endif // STRINGZILLA_ARCH_WASM_

#endif // STRINGZILLA_HASH_V128RELAXED_H_
