/**
 *  @file include/stringzilla/hash/v128.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief WebAssembly SIMD128 backend for hash.
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_V128_H_
#define STRINGZILLA_HASH_V128_H_

#include "stringzilla/types.h"

#if STRINGZILLA_ARCH_WASM_
#if STRINGZILLA_ARCH_WASM_V128_

#include "stringzilla/hash/serial.h"
#include "stringzilla/compare/v128.h" // `sz_load_partial_v128_`, `sz_store_partial_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

STRINGZILLA_INLINE sz_u64_t sz_bytesum_v128_(sz_cptr_t text, sz_size_t length) {
    // WASM SIMD128 has no `psadbw`. The hot path keeps an 8-lane u16 accumulator entirely in a
    // vector register and folds raw bytes into it with a single `extadd_pairwise` per 16 bytes:
    // there are NO widening/extend/64-bit-add reductions inside the loop. Each u16 lane sums two
    // byte columns, so after `k` iterations a lane holds at most `2 * k * 255`; it stays below
    // 65535 for `k <= 128`. We therefore flush the u16 accumulator into a wide u64 accumulator
    // every 128 iterations (2 KB), and do one horizontal reduction at the very end.
    sz_u128_vec_t sum16_vec, sum64_vec;
    sum16_vec.v128 = wasm_u64x2_splat(0); // 8x u16 partials
    sum64_vec.v128 = wasm_u64x2_splat(0); // 2x u64 partials

    while (length >= 16) {
        // Process up to 128 blocks before the u16 lanes could overflow.
        sz_size_t blocks = length / 16;
        if (blocks > 128) blocks = 128;
        length -= blocks * 16;
        for (sz_size_t block_index = 0; block_index < blocks; ++block_index, text += 16) {
            v128_t vec_u8x16 = wasm_v128_load(text);
            // 16x u8 -> 8x u16 pairwise sums, accumulated in-lane (associative, no reduction).
            sum16_vec.v128 = wasm_i16x8_add(sum16_vec.v128, wasm_u16x8_extadd_pairwise_u8x16(vec_u8x16));
        }
        // Flush: widen the 8x u16 partials to 4x u32, then to 2x u64, and fold into `sum64`.
        v128_t pair32_u32x4 = wasm_u32x4_extadd_pairwise_u16x8(sum16_vec.v128);
        sum64_vec.v128 = wasm_i64x2_add( //
            sum64_vec.v128,
            wasm_i64x2_add(wasm_u64x2_extend_low_u32x4(pair32_u32x4), wasm_u64x2_extend_high_u32x4(pair32_u32x4)));
        sum16_vec.v128 = wasm_u64x2_splat(0);
    }

    sz_u64_t sum = sum64_vec.u64s[0] + sum64_vec.u64s[1];
    while (length--) sum += *(sz_u8_t const *)text++;
    return sum;
}

/** Evaluate a GF(2)-linear byte map <tt>x -> low_table[x&0xF] ^ high_table[x>>4]</tt> across
 *  all 16 lanes. */
STRINGZILLA_INLINE v128_t sz_aes_linear_v128_(v128_t low_table_u8x16, v128_t high_table_u8x16, v128_t x_u8x16) {
    v128_t low_nibbles_u8x16 = wasm_v128_and(x_u8x16, wasm_i8x16_splat((sz_i8_t)0x0F));
    v128_t high_nibbles_u8x16 = wasm_u8x16_shr(x_u8x16, 4);
    return wasm_v128_xor(wasm_i8x16_swizzle(low_table_u8x16, low_nibbles_u8x16),
                         wasm_i8x16_swizzle(high_table_u8x16, high_nibbles_u8x16));
}

/** GF(2⁴) (modulus x⁴+x+1) lane-wise multiply via log/antilog swizzles with zero masking. */
STRINGZILLA_INLINE v128_t sz_aes_gf4_mul_v128_(v128_t a_u8x16, v128_t b_u8x16) {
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

    // `sum = log[a] + log[b]` ranges over 0..28; the low antilog swizzle covers 0..15 (others -> 0),
    // and the high antilog swizzle is fed `sum - 16` so it covers 16..28 (others wrap >= 16 -> 0).
    v128_t sum_u8x16 = wasm_i8x16_add(wasm_i8x16_swizzle(log_u8x16, a_u8x16), wasm_i8x16_swizzle(log_u8x16, b_u8x16));
    v128_t product_u8x16 = wasm_v128_xor(
        wasm_i8x16_swizzle(exp_lo_u8x16, sum_u8x16),
        wasm_i8x16_swizzle(exp_hi_u8x16, wasm_i8x16_sub(sum_u8x16, wasm_i8x16_splat(16))));
    // Force a zero result wherever either operand was zero (`log[0]` is otherwise indistinguishable).
    v128_t any_zero_u8x16 = wasm_v128_or(wasm_i8x16_eq(a_u8x16, zero_u8x16), wasm_i8x16_eq(b_u8x16, zero_u8x16));
    return wasm_v128_andnot(product_u8x16, any_zero_u8x16);
}

/**
 *  @brief Bit-exact @c _mm_aesenc_si128 for one round, identical
 *      to @c sz_emulate_aesenc_si128_serial_.
 *  @return <tt>MixColumns(SubBytes(ShiftRows(state))) ^ round_key</tt>, computed with the
 *      vpaes tower field.
 */
STRINGZILLA_INLINE sz_u128_vec_t sz_emulate_aesenc_v128_(sz_u128_vec_t state_vec, sz_u128_vec_t round_key_vec) {
    // GF(2⁸) ↔ GF(2⁴)² change-of-basis (forward `M` and inverse `M^-1`), as linear nibble tables.
    static sz_align_(16) sz_u8_t const fwd_lo[16] = {0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67,
                                                     0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b};
    static sz_align_(16) sz_u8_t const fwd_hi[16] = {0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd,
                                                     0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38};
    static sz_align_(16) sz_u8_t const inv_lo[16] = {0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd,
                                                     0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1, 0xec, 0xed};
    static sz_align_(16) sz_u8_t const inv_hi[16] = {0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18,
                                                     0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1, 0x61, 0xc3};
    // AES affine map (constant `0x63` folded into the low table) as linear nibble tables.
    static sz_align_(16) sz_u8_t const aff_lo[16] = {0x63, 0x7c, 0x5d, 0x42, 0x1f, 0x00, 0x21, 0x3e,
                                                     0x9b, 0x84, 0xa5, 0xba, 0xe7, 0xf8, 0xd9, 0xc6};
    static sz_align_(16) sz_u8_t const aff_hi[16] = {0x00, 0xf1, 0xe3, 0x12, 0xc7, 0x36, 0x24, 0xd5,
                                                     0x8f, 0x7e, 0x6c, 0x9d, 0x48, 0xb9, 0xab, 0x5a};
    // GF(2⁴) inverse, square, and `square * N` (N = 8) nibble tables.
    static sz_align_(16) sz_u8_t const gf4_inv[16] = {0x00, 0x01, 0x09, 0x0e, 0x0d, 0x0b, 0x07, 0x06,
                                                      0x0f, 0x02, 0x0c, 0x05, 0x0a, 0x04, 0x03, 0x08};
    static sz_align_(16) sz_u8_t const gf4_sqr[16] = {0x00, 0x01, 0x04, 0x05, 0x03, 0x02, 0x07, 0x06,
                                                      0x0c, 0x0d, 0x08, 0x09, 0x0f, 0x0e, 0x0b, 0x0a};
    static sz_align_(16) sz_u8_t const gf4_sqr_n[16] = {0x00, 0x08, 0x06, 0x0e, 0x0b, 0x03, 0x0d, 0x05,
                                                        0x0a, 0x02, 0x0c, 0x04, 0x01, 0x09, 0x07, 0x0f};
    // ShiftRows (fused with the serial byte de-interleave) and within-row column rotate, as swizzles.
    static sz_align_(16) sz_u8_t const shift_rows[16] = {0x00, 0x05, 0x0a, 0x0f, 0x04, 0x09, 0x0e, 0x03,
                                                         0x08, 0x0d, 0x02, 0x07, 0x0c, 0x01, 0x06, 0x0b};
    static sz_align_(16) sz_u8_t const next_col[16] = {0x01, 0x02, 0x03, 0x00, 0x05, 0x06, 0x07, 0x04,
                                                       0x09, 0x0a, 0x0b, 0x08, 0x0d, 0x0e, 0x0f, 0x0c};

    v128_t state_u8x16 = state_vec.v128;
    v128_t low_nibble_mask_u8x16 = wasm_i8x16_splat((sz_i8_t)0x0F);

    // SubBytes: inverse in GF(2⁸) via the tower field, then the AES affine map.
    v128_t mapped_u8x16 = sz_aes_linear_v128_(wasm_v128_load(fwd_lo), wasm_v128_load(fwd_hi), state_u8x16);
    v128_t high_nibble_u8x16 = wasm_u8x16_shr(mapped_u8x16, 4);                   // high nibble = `a_hi`
    v128_t low_nibble_u8x16 = wasm_v128_and(mapped_u8x16, low_nibble_mask_u8x16); // low nibble  = `a_lo`

    // d = a_hi^2 * N  ^  a_hi * a_lo  ^  a_lo^2   (all in GF(2⁴))
    v128_t high_sqr_n_u8x16 = wasm_i8x16_swizzle(wasm_v128_load(gf4_sqr_n), high_nibble_u8x16);
    v128_t high_low_product_u8x16 = sz_aes_gf4_mul_v128_(high_nibble_u8x16, low_nibble_u8x16);
    v128_t low_sqr_u8x16 = wasm_i8x16_swizzle(wasm_v128_load(gf4_sqr), low_nibble_u8x16);
    v128_t d_u8x16 = wasm_v128_xor(wasm_v128_xor(high_sqr_n_u8x16, high_low_product_u8x16), low_sqr_u8x16);
    v128_t d_inv_u8x16 = wasm_i8x16_swizzle(wasm_v128_load(gf4_inv), d_u8x16);

    v128_t high_inverse_u8x16 = sz_aes_gf4_mul_v128_(high_nibble_u8x16, d_inv_u8x16);
    v128_t low_inverse_u8x16 = sz_aes_gf4_mul_v128_(wasm_v128_xor(high_nibble_u8x16, low_nibble_u8x16), d_inv_u8x16);
    v128_t inverted_u8x16 = wasm_v128_or(wasm_i8x16_shl(high_inverse_u8x16, 4),
                                         low_inverse_u8x16); // recombine nibbles into the byte

    v128_t back_u8x16 = sz_aes_linear_v128_(wasm_v128_load(inv_lo), wasm_v128_load(inv_hi), inverted_u8x16);
    v128_t subbed_u8x16 = sz_aes_linear_v128_(wasm_v128_load(aff_lo), wasm_v128_load(aff_hi), back_u8x16);

    // ShiftRows: one swizzle (also de-interleaves into the serial row-major layout).
    v128_t shifted_u8x16 = wasm_i8x16_swizzle(subbed_u8x16, wasm_v128_load(shift_rows));

    // MixColumns: U (row XOR) plus xtime of adjacent column differences.
    v128_t col_table_u8x16 = wasm_v128_load(next_col);
    v128_t col1_u8x16 = wasm_i8x16_swizzle(shifted_u8x16, col_table_u8x16);
    v128_t col2_u8x16 = wasm_i8x16_swizzle(col1_u8x16, col_table_u8x16);
    v128_t col3_u8x16 = wasm_i8x16_swizzle(col2_u8x16, col_table_u8x16);
    v128_t row_xor_u8x16 = wasm_v128_xor(wasm_v128_xor(shifted_u8x16, col1_u8x16),
                                         wasm_v128_xor(col2_u8x16, col3_u8x16));

    v128_t diff_u8x16 = wasm_v128_xor(shifted_u8x16, col1_u8x16); // s[c] ^ s[c+1]
    v128_t need_reduce_u8x16 = wasm_i8x16_shr(diff_u8x16, 7);     // 0xFF where the top bit is set, else 0x00
    v128_t reduce_u8x16 = wasm_v128_and(need_reduce_u8x16, wasm_i8x16_splat((sz_i8_t)0x1B));
    v128_t xtime_u8x16 = wasm_v128_xor(wasm_i8x16_shl(diff_u8x16, 1), reduce_u8x16);

    v128_t mixed_u8x16 = wasm_v128_xor(wasm_v128_xor(shifted_u8x16, row_xor_u8x16), xtime_u8x16);

    // AddRoundKey.
    sz_u128_vec_t result_vec;
    result_vec.v128 = wasm_v128_xor(mixed_u8x16, round_key_vec.v128);
    return result_vec;
}

/** Vectorized counterpart of @c sz_emulate_shuffle_epi8_serial_ using one @c wasm_i8x16_swizzle. */
STRINGZILLA_INLINE sz_u128_vec_t sz_emulate_shuffle_epi8_v128_(sz_u128_vec_t state_vec, v128_t order_u8x16) {
    sz_u128_vec_t result_vec;
    result_vec.v128 = wasm_i8x16_swizzle(state_vec.v128, order_u8x16);
    return result_vec;
}

#pragma region Hash with SIMD128 AES

STRINGZILLA_INLINE void sz_hash_state_short_init_v128_(sz_hash_state_aligned_for_short_t *state, sz_u64_t seed) {
    sz_hash_state_short_init_serial_(state, seed);
}

STRINGZILLA_INLINE void sz_hash_state_short_update_v128_(sz_hash_state_aligned_for_short_t *state,
                                                         sz_u128_vec_t block_vec) {
    v128_t shuffle_u8x16 = wasm_v128_load(sz_hash_u8x16x4_shuffle_());
    state->aes = sz_emulate_aesenc_v128_(state->aes, block_vec);
    state->sum = sz_emulate_shuffle_epi8_v128_(state->sum, shuffle_u8x16);
    state->sum.v128 = wasm_i64x2_add(state->sum.v128, block_vec.v128);
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_short_finalize_v128_(sz_hash_state_aligned_for_short_t const *state,
                                                               sz_size_t length) {
    sz_u128_vec_t key_with_length_vec = state->key;
    key_with_length_vec.u64s[0] += length;
    sz_u128_vec_t mixed_vec = sz_emulate_aesenc_v128_(state->sum, state->aes);
    sz_u128_vec_t mixed_in_register_vec = sz_emulate_aesenc_v128_(
        sz_emulate_aesenc_v128_(mixed_vec, key_with_length_vec), mixed_vec);
    return mixed_in_register_vec.u64s[0];
}

/** Loads the packed public state into the aligned internal twin (4x @c wasm_v128_load
 *  per 64-byte field). */
STRINGZILLA_INLINE sz_hash_state_aligned_t sz_hash_state_load_v128_(sz_hash_state_t const *packed) {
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
STRINGZILLA_INLINE void sz_hash_state_store_v128_(sz_hash_state_t *packed, sz_hash_state_aligned_t const *state) {
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_size_t const offset = lane_index * 16;
        wasm_v128_store(packed->aes + offset, state->aes.u128s[lane_index].v128);
        wasm_v128_store(packed->sum + offset, state->sum.u128s[lane_index].v128);
        wasm_v128_store(packed->ins + offset, state->ins.u128s[lane_index].v128);
    }
    wasm_v128_store(packed->key, state->key.v128);
    packed->ins_length = state->ins_length;
}

STRINGZILLA_INLINE void sz_hash_state_absorb_v128_(sz_hash_state_aligned_t *state) {
    v128_t shuffle_u8x16 = wasm_v128_load(sz_hash_u8x16x4_shuffle_());
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_u128_vec_t ins_vec = state->ins.u128s[lane_index];
        state->aes.u128s[lane_index] = sz_emulate_aesenc_v128_(state->aes.u128s[lane_index], ins_vec);
        state->sum.u128s[lane_index] = sz_emulate_shuffle_epi8_v128_(state->sum.u128s[lane_index], shuffle_u8x16);
        state->sum.u128s[lane_index].v128 = wasm_i64x2_add(state->sum.u128s[lane_index].v128, ins_vec.v128);
    }
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_finalize_v128_(sz_hash_state_aligned_t state) {
    v128_t shuffle_u8x16 = wasm_v128_load(sz_hash_u8x16x4_shuffle_());
    sz_u128_vec_t key_with_length_vec;
    key_with_length_vec.u64s[0] = state.key.u64s[0] + state.ins_length;
    key_with_length_vec.u64s[1] = state.key.u64s[1];

    sz_u128_vec_t ins0_vec = state.ins.u128s[0], ins1_vec = state.ins.u128s[1];
    sz_u128_vec_t ins2_vec = state.ins.u128s[2], ins3_vec = state.ins.u128s[3];

    // Fold the deferred final block (still buffered in `ins` - a full 64 bytes or a zero-padded tail) into each
    // lane. Folding the last block here, rather than in `update`, lets both one-shot `sz_hash` and the streaming
    // digest defer it and share this single finalization with no state copy.
    sz_u128_vec_t aes0_vec = sz_emulate_aesenc_v128_(state.aes.u128s[0], ins0_vec);
    sz_u128_vec_t aes1_vec = sz_emulate_aesenc_v128_(state.aes.u128s[1], ins1_vec);
    sz_u128_vec_t aes2_vec = sz_emulate_aesenc_v128_(state.aes.u128s[2], ins2_vec);
    sz_u128_vec_t aes3_vec = sz_emulate_aesenc_v128_(state.aes.u128s[3], ins3_vec);
    sz_u128_vec_t sum0_vec = sz_emulate_shuffle_epi8_v128_(state.sum.u128s[0], shuffle_u8x16);
    sz_u128_vec_t sum1_vec = sz_emulate_shuffle_epi8_v128_(state.sum.u128s[1], shuffle_u8x16);
    sz_u128_vec_t sum2_vec = sz_emulate_shuffle_epi8_v128_(state.sum.u128s[2], shuffle_u8x16);
    sz_u128_vec_t sum3_vec = sz_emulate_shuffle_epi8_v128_(state.sum.u128s[3], shuffle_u8x16);
    sum0_vec.v128 = wasm_i64x2_add(sum0_vec.v128, ins0_vec.v128);
    sum1_vec.v128 = wasm_i64x2_add(sum1_vec.v128, ins1_vec.v128);
    sum2_vec.v128 = wasm_i64x2_add(sum2_vec.v128, ins2_vec.v128);
    sum3_vec.v128 = wasm_i64x2_add(sum3_vec.v128, ins3_vec.v128);

    sz_u128_vec_t mixed0_vec = sz_emulate_aesenc_v128_(sum0_vec, aes0_vec);
    sz_u128_vec_t mixed1_vec = sz_emulate_aesenc_v128_(sum1_vec, aes1_vec);
    sz_u128_vec_t mixed2_vec = sz_emulate_aesenc_v128_(sum2_vec, aes2_vec);
    sz_u128_vec_t mixed3_vec = sz_emulate_aesenc_v128_(sum3_vec, aes3_vec);

    sz_u128_vec_t mixed01_vec = sz_emulate_aesenc_v128_(mixed0_vec, mixed1_vec);
    sz_u128_vec_t mixed23_vec = sz_emulate_aesenc_v128_(mixed2_vec, mixed3_vec);
    sz_u128_vec_t mixed_vec = sz_emulate_aesenc_v128_(mixed01_vec, mixed23_vec);

    sz_u128_vec_t mixed_in_register_vec = sz_emulate_aesenc_v128_(
        sz_emulate_aesenc_v128_(mixed_vec, key_with_length_vec), mixed_vec);
    return mixed_in_register_vec.u64s[0];
}

STRINGZILLA_INLINE STRINGZILLA_NO_STACK_PROTECTOR_ sz_u64_t sz_hash_v128_(sz_cptr_t start, sz_size_t length,
                                                                          sz_u64_t seed) {
    if (length <= 16) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_v128_(&state, seed);
        sz_u128_vec_t data_vec;
        data_vec.v128 = sz_load_partial_v128_(start, length);
        sz_hash_state_short_update_v128_(&state, data_vec);
        return sz_hash_state_short_finalize_v128_(&state, length);
    }
    else if (length <= 32) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_v128_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec;
        data0_vec.v128 = wasm_v128_load(start);
        data1_vec.v128 = wasm_v128_load(start + length - 16);
        sz_hash_shift_in_register_serial_(&data1_vec, (int)(32 - length));
        sz_hash_state_short_update_v128_(&state, data0_vec);
        sz_hash_state_short_update_v128_(&state, data1_vec);
        return sz_hash_state_short_finalize_v128_(&state, length);
    }
    else if (length <= 48) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_v128_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec;
        data0_vec.v128 = wasm_v128_load(start);
        data1_vec.v128 = wasm_v128_load(start + 16);
        data2_vec.v128 = wasm_v128_load(start + length - 16);
        sz_hash_shift_in_register_serial_(&data2_vec, (int)(48 - length));
        sz_hash_state_short_update_v128_(&state, data0_vec);
        sz_hash_state_short_update_v128_(&state, data1_vec);
        sz_hash_state_short_update_v128_(&state, data2_vec);
        return sz_hash_state_short_finalize_v128_(&state, length);
    }
    else if (length <= 64) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_v128_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec, data3_vec;
        data0_vec.v128 = wasm_v128_load(start);
        data1_vec.v128 = wasm_v128_load(start + 16);
        data2_vec.v128 = wasm_v128_load(start + 32);
        data3_vec.v128 = wasm_v128_load(start + length - 16);
        sz_hash_shift_in_register_serial_(&data3_vec, (int)(64 - length));
        sz_hash_state_short_update_v128_(&state, data0_vec);
        sz_hash_state_short_update_v128_(&state, data1_vec);
        sz_hash_state_short_update_v128_(&state, data2_vec);
        sz_hash_state_short_update_v128_(&state, data3_vec);
        return sz_hash_state_short_finalize_v128_(&state, length);
    }
    else {
        sz_align_(64) sz_hash_state_aligned_t state;
        sz_hash_state_init_serial_((sz_hash_state_t *)&state, seed);

        // Absorb every full 64-byte block except the last; the final block (a full 64 or a partial
        // tail) stays buffered in `ins` for `sz_hash_state_finalize_v128_` to fold - the same
        // deferral the streaming path uses.
        for (; state.ins_length + 64 < length; state.ins_length += 64) {
            for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index)
                state.ins.u128s[lane_index].v128 = wasm_v128_load(start + state.ins_length + lane_index * 16);
            sz_hash_state_absorb_v128_(&state);
        }

        // Stage the final [ins_length, length) bytes (1..64) into a zero-padded buffer; finalize folds them.
        v128_t const zero_u64x2 = wasm_u64x2_splat(0);
        for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) state.ins.u128s[lane_index].v128 = zero_u64x2;
        sz_size_t const tail_length = length - state.ins_length;
        for (sz_size_t byte_index = 0; byte_index < tail_length; ++byte_index)
            state.ins.u8s[byte_index] = start[state.ins_length + byte_index];
        state.ins_length = length;
        return sz_hash_state_finalize_v128_(state);
    }
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_digest_v128_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state = sz_hash_state_load_v128_(packed);
    sz_size_t length = state.ins_length;
    // Inputs longer than one block fold through the full four-lane state. The deferred final block is still
    // buffered in `ins`, and `sz_hash_state_finalize_v128_` folds it - so this is a plain, copy-free finalize
    // that reproduces one-shot `sz_hash` exactly. A length of exactly 64 uses the minimal (<=64) path below.
    if (length > 64) return sz_hash_state_finalize_v128_(state);

    sz_hash_state_aligned_for_short_t minimal_state;
    minimal_state.key = state.key;
    minimal_state.aes = state.aes.u128s[0];
    minimal_state.sum = state.sum.u128s[0];
    if (length <= 16) {
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[0]);
        return sz_hash_state_short_finalize_v128_(&minimal_state, length);
    }
    else if (length <= 32) {
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[1]);
        return sz_hash_state_short_finalize_v128_(&minimal_state, length);
    }
    else if (length <= 48) {
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[2]);
        return sz_hash_state_short_finalize_v128_(&minimal_state, length);
    }
    else {
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[2]);
        sz_hash_state_short_update_v128_(&minimal_state, state.ins.u128s[3]);
        return sz_hash_state_short_finalize_v128_(&minimal_state, length);
    }
}

#pragma region Multi Seed Hashing

/**
 *  @brief Replays prepared text-lanes through the SIMD128 minimal AES state for a single seed.
 *  @return 64-bit hash, bit-identical to <tt>sz_hash_v128(text, length, seed)</tt> (hence to serial).
 *  @sa sz_hash_multiseed_replay_serial_, sz_hash_multiseed_prepare_serial_
 */
STRINGZILLA_INLINE sz_u64_t sz_hash_multiseed_replay_v128_(sz_u512_vec_t const *text_lanes_vec,
                                                           sz_size_t text_lanes_count, sz_size_t length,
                                                           sz_u64_t seed) {
    sz_align_(16) sz_hash_state_aligned_for_short_t state;
    sz_hash_state_short_init_v128_(&state, seed);
    for (sz_size_t lane_index = 0; lane_index < text_lanes_count; ++lane_index)
        sz_hash_state_short_update_v128_(&state, text_lanes_vec->u128s[lane_index]);
    return sz_hash_state_short_finalize_v128_(&state, length);
}

#pragma endregion Multi Seed Hashing

#pragma endregion Hash with SIMD128 AES

/** 32-bit lane-wise rotate-right (no native WASM rotate; built from two shifts and an OR). */
STRINGZILLA_INLINE v128_t sz_sha256_rotr_v128_(v128_t x_u32x4, int count) {
    return wasm_v128_or(wasm_u32x4_shr(x_u32x4, count), wasm_i32x4_shl(x_u32x4, 32 - count));
}

/** 4-wide @c sigma0 of the message schedule: ROTR(x,7) ^ ROTR(x,18) ^ SHR(x,3). */
STRINGZILLA_INLINE v128_t sz_sha256_sigma0_lower_v128_(v128_t x_u32x4) {
    return wasm_v128_xor(wasm_v128_xor(sz_sha256_rotr_v128_(x_u32x4, 7), sz_sha256_rotr_v128_(x_u32x4, 18)),
                         wasm_u32x4_shr(x_u32x4, 3));
}

/** 4-wide @c sigma1 of the message schedule: ROTR(x,17) ^ ROTR(x,19) ^ SHR(x,10). */
STRINGZILLA_INLINE v128_t sz_sha256_sigma1_lower_v128_(v128_t x_u32x4) {
    return wasm_v128_xor(wasm_v128_xor(sz_sha256_rotr_v128_(x_u32x4, 17), sz_sha256_rotr_v128_(x_u32x4, 19)),
                         wasm_u32x4_shr(x_u32x4, 10));
}

/**
 *  @brief Process one 64-byte block with a SIMD message schedule, bit-exact with
 *      the serial reference.
 *
 *  The 64-round compression is sequential in <tt>a..h</tt>, so it stays scalar; the gain is the message
 *  schedule, computed four words per @c i32x4 (the Gueron-Krasnov layout). <tt>W[i]</tt> needs
 *  <tt>sigma1(W[i-2])</tt>, so within a group of four the upper two lanes depend on the lower two just
 *  computed — handled with a two-phase @c sigma1 and a final lane blend. The input words are loaded
 *  big-endian via one shuffle.
 */
STRINGZILLA_INLINE void sz_sha256_process_block_v128_(
    sz_u32_t hash[sz_at_least_(8)], sz_u8_t const block[sz_at_least_(STRINGZILLA_SHA256_BLOCK_LENGTH)]) {
    sz_u32_t const *round_constants = sz_sha256_round_constants_();
    sz_align_(16) sz_u32_t w[64];

    // Load the first 16 words big-endian: reverse the 4 bytes of each 32-bit word. This is a
    // compile-time-constant permutation, so `wasm_i8x16_shuffle` (a fixed lane shuffle) is optimal
    // — there is no data-dependent table here, hence nothing for `relaxed_swizzle` to accelerate.
    for (sz_size_t group_index = 0; group_index < 4; ++group_index) {
        v128_t loaded_u8x16 = wasm_v128_load(block + group_index * 16);
        wasm_v128_store(&w[group_index * 4], wasm_i8x16_shuffle(loaded_u8x16, loaded_u8x16, 3, 2, 1, 0, 7, 6, 5, 4, 11,
                                                                10, 9, 8, 15, 14, 13, 12));
    }

    // Extend to 64 words, four at a time.
    for (sz_size_t word_index = 16; word_index < 64; word_index += 4) {
        v128_t w_m16_u32x4 = wasm_v128_load(&w[word_index - 16]);
        v128_t w_m15_u32x4 = wasm_v128_load(&w[word_index - 15]);
        v128_t w_m7_u32x4 = wasm_v128_load(&w[word_index - 7]);
        v128_t w_m2_u32x4 = wasm_v128_load(
            &w[word_index - 2]); // lanes 2,3 = W[i],W[i+1] are still zero (computed below)
        v128_t partial_u32x4 = wasm_i32x4_add(wasm_i32x4_add(w_m16_u32x4, sz_sha256_sigma0_lower_v128_(w_m15_u32x4)),
                                              w_m7_u32x4);
        // Phase 1: sigma1 of lanes 0,1 (W[i-2],W[i-1]) gives correct W[i],W[i+1] in t0's low lanes.
        v128_t t0_u32x4 = wasm_i32x4_add(partial_u32x4, sz_sha256_sigma1_lower_v128_(w_m2_u32x4));
        // Phase 2: feed those W[i],W[i+1] into lanes 2,3 for the remaining sigma1.
        v128_t w_hi_u32x4 = wasm_i32x4_shuffle(t0_u32x4, t0_u32x4, 0, 1, 0, 1); // lanes 2,3 = W[i],W[i+1]
        v128_t t1_u32x4 = wasm_i32x4_add(partial_u32x4, sz_sha256_sigma1_lower_v128_(w_hi_u32x4));
        // Blend: low two lanes from phase 1, high two from phase 2.
        wasm_v128_store(&w[word_index], wasm_i32x4_shuffle(t0_u32x4, t1_u32x4, 0, 1, 6, 7));
    }

    sz_u32_t a = hash[0], b = hash[1], c = hash[2], d = hash[3];
    sz_u32_t e = hash[4], f = hash[5], g = hash[6], h = hash[7];
    for (sz_size_t round_index = 0; round_index < 64; ++round_index) {
        sz_u32_t temp1 = h + sz_sha256_sigma1_(e) + sz_sha256_ch_(e, f, g) + round_constants[round_index] +
                         w[round_index];
        sz_u32_t temp2 = sz_sha256_sigma0_(a) + sz_sha256_maj_(a, b, c);
        h = g, g = f, f = e;
        e = d + temp1;
        d = c, c = b, b = a;
        a = temp1 + temp2;
    }
    hash[0] += a, hash[1] += b, hash[2] += c, hash[3] += d;
    hash[4] += e, hash[5] += f, hash[6] += g, hash[7] += h;
}

#if STRINGZILLA_TARGET_V128
#if STRINGZILLA_FAMILY_HASH

STRINGZILLA_API sz_status_t sz_bytesum_v128(sz_cptr_t text, sz_size_t length, sz_u64_t *checksum, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *checksum = sz_bytesum_v128_(text, length);
    return sz_success_k;
}

STRINGZILLA_API STRINGZILLA_NO_STACK_PROTECTOR_ sz_status_t sz_hash_v128(sz_cptr_t start, sz_size_t length,
                                                                         sz_u64_t seed, sz_u64_t *hash,
                                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_v128_(start, length, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_strings_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                 sz_size_t count, sz_u64_t seed, sz_u64_t *hashes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Views arrive 64 at a time, as an accessor costs one indirect call per batch.
    sz_string_view_t views[64];
    for (sz_size_t row = 0; row != count; ++row) {
        if (row % 64 == 0 && order)
            sz_strings_get_(strings, order + row, sz_min_of_two(count - row, (sz_size_t)64), views);
        if (row % 64 == 0 && !order) sz_strings_get_block_(strings, row, views);
        hashes[row] = sz_hash_v128_(views[row % 64].start, views[row % 64].length, seed);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_init_v128(sz_hash_state_t *state, sz_u64_t seed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_init_serial_(state, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_update_v128(sz_hash_state_t *packed, sz_cptr_t text, sz_size_t length,
                                                      sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Load the packed public state, at any alignment, into an aligned twin once, buffer and absorb
    // on it, then store it back.
    sz_hash_state_aligned_t state = sz_hash_state_load_v128_(packed);

    // `ins` is exactly one 64-byte block, four v128 lanes, so buffering is just: track how many
    // bytes it holds, absorb it only once it becomes interior as more bytes arrive, the deferral
    // `digest` needs to choose minimal or full by total length, and append incoming bytes with a
    // contiguous copy. The deferred trailing block reads back as a nonzero multiple of 64 in
    // `ins_length`, which counts as `buffered == 64`. The copy touches only the bytes from
    // `buffered` to `buffered + take`, and `ins` is re-zeroed after each absorb, so the high lanes
    // stay zero-padded for `finalize` to fold.
    v128_t const zero_u64x2 = wasm_u64x2_splat(0);
    sz_size_t buffered = state.ins_length % 64;
    if (buffered == 0 && state.ins_length) buffered = 64;
    while (length) {
        if (buffered == 64) { // the deferred block is now interior - absorb it and re-zero the buffer
            sz_hash_state_absorb_v128_(&state);
            for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) state.ins.u128s[lane_index].v128 = zero_u64x2;
            buffered = 0;
        }
        sz_size_t const take = sz_min_of_two(length, (sz_size_t)64 - buffered);
        for (sz_size_t byte_index = 0; byte_index < take; ++byte_index)
            state.ins.u8s[buffered + byte_index] = text[byte_index];
        buffered += take, text += take, length -= take, state.ins_length += take;
    }
    sz_hash_state_store_v128_(packed, &state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_digest_v128(sz_hash_state_t const *packed, sz_u64_t *hash,
                                                      sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_state_digest_v128_(packed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_fill_random_v128(sz_ptr_t target, sz_size_t length, sz_u64_t nonce, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u64_t const *pi_constants = sz_hash_pi_constants_();
    sz_u128_vec_t input_vec, pi_vec, key_vec, generated_vec;
    for (sz_size_t lane_index = 0; length; ++lane_index) {
        input_vec.v128 = wasm_u64x2_splat(nonce + lane_index); // both 64-bit lanes = nonce + block
        pi_vec.v128 = wasm_v128_load(pi_constants + (lane_index % 4) * 2);
        key_vec.v128 = wasm_v128_xor(pi_vec.v128, wasm_u64x2_splat(nonce)); // key = pi ^ broadcast(nonce)
        generated_vec = sz_emulate_aesenc_v128_(input_vec, key_vec);
        // Emit the whole 16-byte block with one vector store on the hot path; the ragged final
        // block, with fewer than 16 bytes left, defers to the serial byte copy.
        if (length >= 16) { wasm_v128_store(target, generated_vec.v128), target += 16, length -= 16; }
        else { sz_store_partial_v128_(target, generated_vec.v128, length), length = 0; }
    }
    return sz_success_k;
}

/**
 *  @brief Hashes one @c text under many @c seeds, sharing a single normalization pass
 *      for short inputs.
 *
 *  The branchy load + de-interleave of a <tt><= 64</tt> byte input depends only on @b (text,length), so it
 *  is done exactly once, by @c sz_hash_multiseed_prepare_serial_, and replayed through the cheap
 *  SIMD128 AES rounds per seed — amortizing the input-load/tail cost that dominates short-string
 *  hashing. On a 128-bit register each seed's minimal state is a full vector, so seeds are not
 *  lane-packed; the win is the shared normalization plus the faster v128 AES emulation.
 *  Bit-identical to @c sz_hash_multiseed_serial.
 */
STRINGZILLA_API sz_status_t sz_hash_multiseed_v128(sz_cptr_t text, sz_size_t length,             //
                                                   sz_u64_t const *seeds, sz_size_t seeds_count, //
                                                   sz_u64_t *hashes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (seeds_count == 0) return sz_success_k;
    if (seeds_count == 1) {
        hashes[0] = sz_hash_v128_(text, length, seeds[0]);
        return sz_success_k;
    }
    if (length <= 64) {
        sz_u512_vec_t text_lanes_vec;
        sz_size_t const text_lanes_count = sz_hash_multiseed_prepare_serial_(text, length, &text_lanes_vec);
        for (sz_size_t seed_index = 0; seed_index < seeds_count; ++seed_index)
            hashes[seed_index] = sz_hash_multiseed_replay_v128_(&text_lanes_vec, text_lanes_count, length,
                                                                seeds[seed_index]);
    }
    else {
        for (sz_size_t seed_index = 0; seed_index < seeds_count; ++seed_index)
            hashes[seed_index] = sz_hash_v128_(text, length, seeds[seed_index]);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_state_init_v128(sz_sha256_state_t *state, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_init_serial_(state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_state_update_v128(sz_sha256_state_t *state_ptr, sz_cptr_t text, sz_size_t length,
                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Identical driver to `sz_sha256_state_update_serial`, routed through the SIMD block processor.
    sz_u8_t const *input = (sz_u8_t const *)text;
    sz_size_t const current_block_index = state_ptr->block_length / STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const final_block_index = (state_ptr->block_length + length) / STRINGZILLA_SHA256_BLOCK_LENGTH;
    int const stays_in_the_block = current_block_index == final_block_index;
    int const fills_the_block = (state_ptr->block_length + length) % STRINGZILLA_SHA256_BLOCK_LENGTH == 0;

    state_ptr->total_length += length;
    if (stays_in_the_block && !fills_the_block) {
        for (; length; --length, ++state_ptr->block_length, ++input) state_ptr->block[state_ptr->block_length] = *input;
        return sz_success_k;
    }

    sz_size_t const head_length = (STRINGZILLA_SHA256_BLOCK_LENGTH - state_ptr->block_length) %
                                  STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const tail_length = (state_ptr->block_length + length) % STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const body_length = length - head_length - tail_length;

    sz_align_(32) sz_u32_t hash[8];
    for (sz_size_t word_index = 0; word_index < 8; ++word_index) hash[word_index] = state_ptr->hash[word_index];

    if (head_length) {
        for (sz_size_t byte_index = 0; byte_index < head_length; ++byte_index)
            state_ptr->block[state_ptr->block_length++] = input[byte_index];
        sz_sha256_process_block_v128_(hash, state_ptr->block);
        state_ptr->block_length = 0;
        input += head_length;
    }
    for (sz_size_t processed = 0; processed < body_length;
         processed += STRINGZILLA_SHA256_BLOCK_LENGTH, input += STRINGZILLA_SHA256_BLOCK_LENGTH)
        sz_sha256_process_block_v128_(hash, input);
    for (sz_size_t byte_index = 0; byte_index < tail_length; ++byte_index)
        state_ptr->block[byte_index] = input[byte_index];
    state_ptr->block_length = tail_length;

    for (sz_size_t word_index = 0; word_index < 8; ++word_index) state_ptr->hash[word_index] = hash[word_index];
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_state_digest_v128(sz_sha256_state_t const *state,
                                                        sz_u8_t digest[sz_at_least_(STRINGZILLA_SHA256_DIGEST_LENGTH)],
                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_digest_serial_(state, digest);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_V128

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_WASM_V128_
#endif // STRINGZILLA_ARCH_WASM_

#endif // STRINGZILLA_HASH_V128_H_
