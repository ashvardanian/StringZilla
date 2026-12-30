/**
 *  @file include/stringzilla/hash/loongsonasx.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief LoongArch LASX (256-bit) backend for hash.
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_LOONGSONASX_H_
#define STRINGZILLA_HASH_LOONGSONASX_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_LOONGARCH64_
#if STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_

#include "stringzilla/hash/serial.h" // `sz_hash_state_aligned_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

STRINGZILLA_INLINE sz_u64_t sz_bytesum_loongsonasx_(sz_cptr_t text, sz_size_t length) {
    // When the buffer is small, there isn't much to innovate.
    if (length <= 32) { return sz_bytesum_serial_(text, length); }
    else {
        // LASX has no single SAD (`_mm256_sad_epu8`) instruction. Rather than collapse each block
        // all the way down to 64-bit lanes with a 3-stage widening-add chain (4 ops/block), we keep
        // a 16-lane u16 accumulator across the loop and reduce once at the end. Per block we widen
        // each adjacent byte pair into a u16 with `xvhaddw_hu_bu` (one op) and add it into the u16
        // lanes (one op). Each u16 lane grows by at most 2*255 = 510 per block, so 65535/510 = 128
        // blocks fit before overflow; we flush to a u64 accumulator every 120 blocks to stay safe.
        __m256i const zero_u8x32 = __lasx_xvreplgr2vr_b(0);
        __m256i long_sums_u64x4 = zero_u8x32;   // 4x u64 long-term accumulator
        __m256i short_sums_u16x16 = zero_u8x32; // 16x u16 short-term accumulator
        sz_size_t blocks_since_flush = 0;
        for (; length >= 32; text += 32, length -= 32) {
            __m256i text_u8x32 = __lasx_xvld(text, 0);
            short_sums_u16x16 = __lasx_xvadd_h(short_sums_u16x16,
                                               __lasx_xvhaddw_hu_bu(text_u8x32, text_u8x32)); // 16x u16
            if (++blocks_since_flush == 120) {
                // Drain the u16 lanes into the u64 lanes: 16× u16 → 8× u32 → 4× u64.
                __m256i widened_u32x8 = __lasx_xvhaddw_wu_hu(short_sums_u16x16, short_sums_u16x16);
                long_sums_u64x4 = __lasx_xvadd_d(long_sums_u64x4, __lasx_xvhaddw_du_wu(widened_u32x8, widened_u32x8));
                short_sums_u16x16 = zero_u8x32;
                blocks_since_flush = 0;
            }
        }
        // Final drain of any residual u16 lanes.
        {
            __m256i widened_u32x8 = __lasx_xvhaddw_wu_hu(short_sums_u16x16, short_sums_u16x16);
            long_sums_u64x4 = __lasx_xvadd_d(long_sums_u64x4, __lasx_xvhaddw_du_wu(widened_u32x8, widened_u32x8));
        }

        // Reduce the 4 accumulated 64-bit lanes. `xvhaddw_q_d` folds adjacent doublewords into the
        // two 128-bit quadword lanes, lane 0 = sums[0] + sums[1] and lane 1 = sums[2] + sums[3], so
        // one op replaces two of the four extracts to a GPR the naive 4-way sum would need.
        __m256i pairwise_sums_u64x4 = __lasx_xvhaddw_q_d(long_sums_u64x4, long_sums_u64x4);
        sz_u64_t result = (sz_u64_t)__lasx_xvpickve2gr_du(pairwise_sums_u64x4, 0) +
                          (sz_u64_t)__lasx_xvpickve2gr_du(pairwise_sums_u64x4, 2);
        if (length) result += sz_bytesum_serial_(text, length);
        return result;
    }
}

#if STRINGZILLA_TARGET_LOONGSONASX

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_bytesum_loongsonasx(sz_cptr_t text, sz_size_t length, sz_u64_t *checksum,
                                                   sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *checksum = sz_bytesum_loongsonasx_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/*  Vector-permute, tower-field AES round for the LASX backend.
 *
 *  StringZilla's hashing, @c sz_hash, and noise, @c sz_fill_random, are built on a single round of
 *  AES: @c _mm_aesenc_si128 on x86, @c vaeseq and @c vaesmcq on Arm. The base LoongArch LASX ISA
 *  exposes wide integer SIMD but @b no AES acceleration primitives. Instead of falling back to the
 *  byte-serial S-box, we implement Mike Hamburg's "vector permute" (vpaes) AES round in 128-bit
 *  `__lsx_*` lanes: the AES state is exactly 128 bits, so the 128-bit LSX path is the natural fit.
 *
 *  Pipeline of @c sz_emulate_aesenc_loongsonasx_, bit-for-bit equal to
 *  @c sz_emulate_aesenc_si128_serial_:
 *
 *   1. @b ShiftRows is a single @c __lsx_vshuf_b byte permutation applied up-front. The serial
 *      reference folds ShiftRows into its SubBytes indexing; we hoist it so SubBytes can be
 *      lane-parallel.
 *   2. @b SubBytes is computed as GF(2⁸) inversion plus affine via the tower field GF((2⁴)²):
 *        - @c ipt nibble tables map the standard AES basis into the tower basis, with two
 *          @c vshuf_b and an xor,
 *        - the GF(16) inversion of e = h × Y + l uses d = inv4(nu × h² + h × l + l²), h' = h × d
 *          and l' = (h ⊕ l) × d, each GF(16) multiply a log/antilog pair of @c vshuf_b lookups,
 *        - @c sbo nibble tables map back to the standard basis and apply the AES affine, ⊕ 0x63.
 *   3. @b MixColumns is the textbook @c xtime, a @c __lsx_vslli_b plus a conditional 0x1b xor
 *      selected by the sign mask `__lsx_vslti_b(x, 0)`, combined within each 4-byte column.
 *   4. @b AddRoundKey is a single @c __lsx_vxor_v.
 *
 *  The tower isomorphism is a genuine GF(2)-linear field isomorphism, so the nibble decomposition
 *  is exact. Its tables, whose origin is the paper below, are derived offline and verified to
 *  reproduce the AES S-box for all 256 inputs; @c sz_emulate_aesenc_si128_serial_ in
 *  `hash/serial.h` is the byte-exact oracle every output is checked against.
 *
 *  @see Mike Hamburg, "Accelerating AES with Vector Permute Instructions", CHES 2009: https://shiftleft.org/papers/vector_aes/vector_aes.pdf
 *  @see OpenSSL vpaes-x86_64.pl, the constant-time S-box-equivalent reference: https://github.com/openssl/openssl/blob/master/crypto/aes/asm/vpaes-x86_64.pl */

/** Pre-computed vpaes-style nibble tables for the LASX AES round (see derivation above). */
STRINGZILLA_INLINE sz_u8_t const *sz_aes_tables_loongsonasx_(void) {
    // Layout: [iptlo, ipthi, sbolo, sbohi, glog, gexp, ginv, shiftrows] x16 bytes each.
    static sz_align_(64) sz_u8_t const tables[8 * 16] = {
        // k_iptlo
        0x00,
        0x01,
        0x20,
        0x21,
        0x46,
        0x47,
        0x66,
        0x67,
        0x4C,
        0x4D,
        0x6C,
        0x6D,
        0x0A,
        0x0B,
        0x2A,
        0x2B, //
        // k_ipthi
        0x00,
        0x3C,
        0xD5,
        0xE9,
        0x34,
        0x08,
        0xE1,
        0xDD,
        0xE5,
        0xD9,
        0x30,
        0x0C,
        0xD1,
        0xED,
        0x04,
        0x38, //
        // k_sbolo
        0x00,
        0x1F,
        0xB2,
        0xAD,
        0xAB,
        0xB4,
        0x19,
        0x06,
        0x36,
        0x29,
        0x84,
        0x9B,
        0x9D,
        0x82,
        0x2F,
        0x30, //
        // k_sbohi
        0x00,
        0x52,
        0x3E,
        0x6C,
        0x65,
        0x37,
        0x5B,
        0x09,
        0x60,
        0x32,
        0x5E,
        0x0C,
        0x05,
        0x57,
        0x3B,
        0x69, //
        // k_glog  (GF(16) discrete log, base 2, poly 0x13; log[0] unused)
        0x00,
        0x00,
        0x01,
        0x04,
        0x02,
        0x08,
        0x05,
        0x0A,
        0x03,
        0x0E,
        0x09,
        0x07,
        0x06,
        0x0D,
        0x0B,
        0x0C, //
        // k_gexp  (GF(16) antilog; entry 15 wraps to entry 0)
        0x01,
        0x02,
        0x04,
        0x08,
        0x03,
        0x06,
        0x0C,
        0x0B,
        0x05,
        0x0A,
        0x07,
        0x0E,
        0x0F,
        0x0D,
        0x09,
        0x01, //
        // k_ginv  (GF(16) multiplicative inverse; inv[0] = 0)
        0x00,
        0x01,
        0x09,
        0x0E,
        0x0D,
        0x0B,
        0x07,
        0x06,
        0x0F,
        0x02,
        0x0C,
        0x05,
        0x0A,
        0x04,
        0x03,
        0x08, //
        // k_shiftrows (ShiftRows source byte indices, row-major output)
        0x00,
        0x05,
        0x0A,
        0x0F,
        0x04,
        0x09,
        0x0E,
        0x03,
        0x08,
        0x0D,
        0x02,
        0x07,
        0x0C,
        0x01,
        0x06,
        0x0B, //
    };
    return &tables[0];
}

/** @c _mm_shuffle_epi8-equivalent for indices in 0..15 (top bits clear). */
STRINGZILLA_INLINE __m128i sz_lsx_pshufb_(__m128i table_u8x16, __m128i indices_u8x16) {
    // `__lsx_vshuf_b(a, b, c)` masks `c` to 5 bits: 0..15 selects from `b`, 16..31 from `a`.
    // With indices in 0..15 the first operand is irrelevant; we reuse `indices` as a dummy.
    return __lsx_vshuf_b(indices_u8x16, table_u8x16, indices_u8x16);
}

/** Lane-wise GF(16) multiply (poly 0x13) of two nibble vectors via log/antilog tables. */
STRINGZILLA_INLINE __m128i sz_lsx_gf16_mul_(__m128i factor_a_u8x16, __m128i factor_b_u8x16, __m128i gf16_log_u8x16,
                                            __m128i gf16_exp_u8x16, __m128i zero_u8x16) {
    __m128i log_sum_u8x16 = __lsx_vadd_b(sz_lsx_pshufb_(gf16_log_u8x16, factor_a_u8x16),
                                         sz_lsx_pshufb_(gf16_log_u8x16, factor_b_u8x16)); // 0..28
    __m128i fifteen_u8x16 = __lsx_vreplgr2vr_b(15);
    __m128i wraps_mask_u8x16 = __lsx_vsle_b(fifteen_u8x16, log_sum_u8x16); // 0xff where log_sum >= 15
    __m128i folded_log_u8x16 = __lsx_vsub_b(log_sum_u8x16,
                                            __lsx_vand_v(wraps_mask_u8x16, fifteen_u8x16)); // fold into 0..14
    __m128i antilog_product_u8x16 = sz_lsx_pshufb_(gf16_exp_u8x16, folded_log_u8x16);
    __m128i zero_factor_mask_u8x16 = __lsx_vor_v(__lsx_vseq_b(factor_a_u8x16, zero_u8x16),
                                                 __lsx_vseq_b(factor_b_u8x16, zero_u8x16));
    return __lsx_vandn_v(zero_factor_mask_u8x16, antilog_product_u8x16); // (~zero_factor_mask) & antilog_product
}

/**
 *  @brief AES SubBytes on the ShiftRows-permuted state via tower-field GF((2⁴)²)
 *      inversion + affine.
 *  @return The S-box output (with the <tt>^ 0x63</tt> AES affine constant already applied).
 */
STRINGZILLA_INLINE __m128i sz_emulate_aes_subbytes_loongsonasx_( //
    __m128i shifted_state_u8x16, __m128i zero_u8x16, __m128i low_nibble_mask_u8x16, __m128i input_transform_low_u8x16,
    __m128i input_transform_high_u8x16, __m128i sbox_output_low_u8x16, __m128i sbox_output_high_u8x16,
    __m128i gf16_log_u8x16, __m128i gf16_exp_u8x16, __m128i gf16_inverse_u8x16) {
    __m128i state_low_nibbles_u8x16 = __lsx_vand_v(shifted_state_u8x16, low_nibble_mask_u8x16);
    __m128i state_high_nibbles_u8x16 = __lsx_vand_v(__lsx_vsrli_b(shifted_state_u8x16, 4), low_nibble_mask_u8x16);
    __m128i tower_basis_u8x16 = __lsx_vxor_v(sz_lsx_pshufb_(input_transform_low_u8x16, state_low_nibbles_u8x16),
                                             sz_lsx_pshufb_(input_transform_high_u8x16, state_high_nibbles_u8x16));
    __m128i tower_high_u8x16 = __lsx_vand_v(__lsx_vsrli_b(tower_basis_u8x16, 4), low_nibble_mask_u8x16);
    __m128i tower_low_u8x16 = __lsx_vand_v(tower_basis_u8x16, low_nibble_mask_u8x16);
    __m128i tower_low_xor_high_u8x16 = __lsx_vxor_v(tower_low_u8x16, tower_high_u8x16);
    __m128i tower_high_squared_u8x16 = sz_lsx_gf16_mul_(tower_high_u8x16, tower_high_u8x16, gf16_log_u8x16,
                                                        gf16_exp_u8x16, zero_u8x16);
    __m128i tower_nu_u8x16 = __lsx_vreplgr2vr_b(0x08); // the irreducible-polynomial offset of the tower field
    __m128i inverse_denominator_u8x16 = __lsx_vxor_v(
        sz_lsx_gf16_mul_(tower_high_squared_u8x16, tower_nu_u8x16, gf16_log_u8x16, gf16_exp_u8x16, zero_u8x16),
        sz_lsx_gf16_mul_(tower_low_u8x16, tower_low_xor_high_u8x16, gf16_log_u8x16, gf16_exp_u8x16, zero_u8x16));
    __m128i denominator_inverse_u8x16 = sz_lsx_pshufb_(gf16_inverse_u8x16, inverse_denominator_u8x16);
    __m128i inverted_high_u8x16 = sz_lsx_gf16_mul_(tower_high_u8x16, denominator_inverse_u8x16, gf16_log_u8x16,
                                                   gf16_exp_u8x16, zero_u8x16);
    __m128i inverted_low_u8x16 = sz_lsx_gf16_mul_(tower_low_xor_high_u8x16, denominator_inverse_u8x16, gf16_log_u8x16,
                                                  gf16_exp_u8x16, zero_u8x16);
    __m128i inverted_nibbles_u8x16 = __lsx_vor_v(__lsx_vslli_b(inverted_high_u8x16, 4), inverted_low_u8x16);
    __m128i inverted_high_nibbles_u8x16 = __lsx_vand_v(__lsx_vsrli_b(inverted_nibbles_u8x16, 4), low_nibble_mask_u8x16);
    __m128i inverted_low_nibbles_u8x16 = __lsx_vand_v(inverted_nibbles_u8x16, low_nibble_mask_u8x16);
    __m128i sbox_output_u8x16 = __lsx_vxor_v(sz_lsx_pshufb_(sbox_output_low_u8x16, inverted_low_nibbles_u8x16),
                                             sz_lsx_pshufb_(sbox_output_high_u8x16, inverted_high_nibbles_u8x16));
    return __lsx_vxor_v(sbox_output_u8x16, __lsx_vreplgr2vr_b(0x63)); // AES affine constant
}

/**
 *  @brief AES MixColumns over the four 4-byte columns of the S-box output.
 *  @return <tt>c[j] ^ (col_base^col_rot1^col_rot2^col_rot3) ^ xtime(c[j] ^ c[j+1])</tt> per column.
 */
STRINGZILLA_INLINE __m128i sz_emulate_aes_mixcolumns_loongsonasx_(__m128i sbox_output_u8x16) {
    // Build rotate masks on the fly: add j and (j+1 within group) shuffle indices.
    static sz_align_(16) sz_u8_t const rot1_bytes[16] = {1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12};
    static sz_align_(16) sz_u8_t const rot2_bytes[16] = {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13};
    static sz_align_(16) sz_u8_t const rot3_bytes[16] = {3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14};
    __m128i col_base_u8x16 = sbox_output_u8x16;
    __m128i col_rot1_u8x16 = sz_lsx_pshufb_(sbox_output_u8x16, __lsx_vld(rot1_bytes, 0));
    __m128i col_rot2_u8x16 = sz_lsx_pshufb_(sbox_output_u8x16, __lsx_vld(rot2_bytes, 0));
    __m128i col_rot3_u8x16 = sz_lsx_pshufb_(sbox_output_u8x16, __lsx_vld(rot3_bytes, 0));
    __m128i column_rotation_sum_u8x16 = __lsx_vxor_v(__lsx_vxor_v(col_base_u8x16, col_rot1_u8x16),
                                                     __lsx_vxor_v(col_rot2_u8x16, col_rot3_u8x16));
    // xtime(col_base ^ col_rot1): (x << 1) ^ (0x1b where MSB set), with `vslti_b(x, 0)` yielding
    // 0xff for the MSB-set bytes.
    __m128i adjacent_column_xor_u8x16 = __lsx_vxor_v(col_base_u8x16, col_rot1_u8x16);
    __m128i column_xtime_u8x16 = __lsx_vxor_v(
        __lsx_vslli_b(adjacent_column_xor_u8x16, 1),
        __lsx_vand_v(__lsx_vslti_b(adjacent_column_xor_u8x16, 0), __lsx_vreplgr2vr_b(0x1b)));
    return __lsx_vxor_v(__lsx_vxor_v(col_base_u8x16, column_rotation_sum_u8x16), column_xtime_u8x16);
}

/**
 *  @brief Emulates a single @c _mm_aesenc_si128 round on LoongArch LSX (128-bit lanes).
 *  @return Result of <tt>MixColumns(SubBytes(ShiftRows(state))) ^ round_key</tt>, bit-identical to
 *          @c sz_emulate_aesenc_si128_serial_.
 */
STRINGZILLA_INLINE __m128i sz_emulate_aesenc_loongsonasx_(__m128i state_u8x16, __m128i round_key_u8x16) {
    sz_u8_t const *tables = sz_aes_tables_loongsonasx_();
    __m128i zero_u8x16 = __lsx_vreplgr2vr_b(0);
    __m128i low_nibble_mask_u8x16 = __lsx_vreplgr2vr_b(0x0F);
    __m128i input_transform_low_u8x16 = __lsx_vld(tables + 0, 0),
            input_transform_high_u8x16 = __lsx_vld(tables + 16, 0);
    __m128i sbox_output_low_u8x16 = __lsx_vld(tables + 32, 0), sbox_output_high_u8x16 = __lsx_vld(tables + 48, 0);
    __m128i gf16_log_u8x16 = __lsx_vld(tables + 64, 0), gf16_exp_u8x16 = __lsx_vld(tables + 80, 0);
    __m128i gf16_inverse_u8x16 = __lsx_vld(tables + 96, 0), shift_rows_indices_u8x16 = __lsx_vld(tables + 112, 0);

    // (1) ShiftRows up-front so SubBytes is purely lane-parallel.
    __m128i shifted_state_u8x16 = sz_lsx_pshufb_(state_u8x16, shift_rows_indices_u8x16);

    // (2) SubBytes via tower-field inversion + affine.
    __m128i sbox_output_u8x16 = sz_emulate_aes_subbytes_loongsonasx_(
        shifted_state_u8x16, zero_u8x16, low_nibble_mask_u8x16, input_transform_low_u8x16, input_transform_high_u8x16,
        sbox_output_low_u8x16, sbox_output_high_u8x16, gf16_log_u8x16, gf16_exp_u8x16, gf16_inverse_u8x16);

    // (3) MixColumns.
    __m128i mixed_u8x16 = sz_emulate_aes_mixcolumns_loongsonasx_(sbox_output_u8x16);

    // (4) AddRoundKey.
    return __lsx_vxor_v(mixed_u8x16, round_key_u8x16);
}

/** Load 16 bytes from an @c sz_u128_vec_t-style buffer into an LSX register. */
STRINGZILLA_INLINE __m128i sz_lsx_load128_(void const *pointer) { return __lsx_vld(pointer, 0); }

/** Store an LSX register into a 16-byte buffer. */
STRINGZILLA_INLINE void sz_lsx_store128_(void *pointer, __m128i value_u8x16) { __lsx_vst(value_u8x16, pointer, 0); }

STRINGZILLA_INLINE void sz_hash_state_short_init_loongsonasx_(sz_hash_state_aligned_for_short_t *state, sz_u64_t seed) {
    state->key.u64s[0] = seed, state->key.u64s[1] = seed;
    sz_u64_t const *pi = sz_hash_pi_constants_();
    state->aes.u64s[0] = seed ^ pi[0], state->aes.u64s[1] = seed ^ pi[1];
    state->sum.u64s[0] = seed ^ pi[8], state->sum.u64s[1] = seed ^ pi[9];
}

STRINGZILLA_INLINE void sz_hash_state_short_update_loongsonasx_(sz_hash_state_aligned_for_short_t *state,
                                                                sz_u128_vec_t block_vec) {
    sz_u8_t const *shuffle = sz_hash_shuffle_u8x16x4_();
    __m128i aes_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&state->aes), sz_lsx_load128_(&block_vec));
    sz_lsx_store128_(&state->aes, aes_u8x16);
    state->sum = sz_emulate_shuffle_epi8_serial_(state->sum, shuffle);
    state->sum.u64s[0] += block_vec.u64s[0], state->sum.u64s[1] += block_vec.u64s[1];
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_short_finalize_loongsonasx_(sz_hash_state_aligned_for_short_t const *state,
                                                                      sz_size_t length) {
    sz_u128_vec_t key_with_length_vec = state->key;
    key_with_length_vec.u64s[0] += length;
    __m128i mixed_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&state->sum), sz_lsx_load128_(&state->aes));
    __m128i mixed_in_register_u8x16 = sz_emulate_aesenc_loongsonasx_(
        sz_emulate_aesenc_loongsonasx_(mixed_u8x16, sz_lsx_load128_(&key_with_length_vec)), mixed_u8x16);
    sz_u128_vec_t result_vec;
    sz_lsx_store128_(&result_vec, mixed_in_register_u8x16);
    return result_vec.u64s[0];
}

STRINGZILLA_INLINE sz_hash_state_aligned_t sz_hash_state_load_loongsonasx_(sz_hash_state_t const *packed);
STRINGZILLA_INLINE void sz_hash_state_store_loongsonasx_(sz_hash_state_t *packed, sz_hash_state_aligned_t const *state);
STRINGZILLA_INLINE void sz_hash_state_absorb_loongsonasx_(sz_hash_state_aligned_t *state);
STRINGZILLA_INLINE sz_u64_t sz_hash_state_finalize_loongsonasx_(sz_hash_state_aligned_t state);

/** The @p length bytes, at most a lane, of @p text, zeros past them, from overlapping reads inside
 *  it, as a byte loop would stall on store forwarding. */
STRINGZILLA_INLINE sz_u128_vec_t sz_load_short_loongsonasx_(sz_cptr_t text, sz_size_t length) {
    sz_u64_t low = 0, high = 0;
    if (length >= 8) {
        // Two half shifts, as a span of eight bytes shifts the whole word out.
        sz_size_t const passed = 16 - length;
        low = sz_u64_load(text).u64;
        high = (sz_u64_load(text + length - 8).u64 >> (passed * 4)) >> (passed * 4);
    }
    else if (length >= 4) {
        low = (sz_u64_t)sz_u32_load(text).u32 | ((sz_u64_t)sz_u32_load(text + length - 4).u32 << ((length - 4) * 8));
    }
    else if (length) {
        sz_size_t const middle = length / 2;
        low = (sz_u64_t)(sz_u8_t)text[0] | ((sz_u64_t)(sz_u8_t)text[middle] << (middle * 8)) |
              ((sz_u64_t)(sz_u8_t)text[length - 1] << ((length - 1) * 8));
    }
    sz_u128_vec_t lane_vec;
    lane_vec.lsx = __lsx_vinsgr2vr_d(__lsx_vreplgr2vr_d((long long)low), (long long)high, 1);
    return lane_vec;
}

/** Loads the @p length bytes, at most 64, of @p text into 4 lanes, zeros past them. */
STRINGZILLA_INLINE void sz_load_block_loongsonasx_(sz_cptr_t text, sz_size_t length,
                                                   __m128i quarters_u8x16[sz_at_least_(4)]) {
    for (sz_size_t quarter = 0; quarter != 4; ++quarter) {
        sz_size_t const quarter_length = sz_min_of_two(length, 16);
        quarters_u8x16[quarter] = quarter_length == 16 ? __lsx_vld(text, 0)
                                                       : sz_load_short_loongsonasx_(text, quarter_length).lsx;
        text += quarter_length, length -= quarter_length;
    }
}

STRINGZILLA_INLINE STRINGZILLA_NO_STACK_PROTECTOR_ sz_u64_t sz_hash_loongsonasx_(sz_cptr_t start, sz_size_t length,
                                                                                 sz_u64_t seed) {
    if (length <= 16) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_loongsonasx_(&state, seed);
        sz_u128_vec_t const data_vec = sz_load_short_loongsonasx_(start, length);
        sz_hash_state_short_update_loongsonasx_(&state, data_vec);
        return sz_hash_state_short_finalize_loongsonasx_(&state, length);
    }
    else if (length <= 32) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_loongsonasx_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec;
        data0_vec.lsx = __lsx_vld(start, 0);
        data1_vec.lsx = __lsx_vld(start + length - 16, 0);
        sz_hash_shift_in_register_serial_(&data1_vec, (int)(32 - length));
        sz_hash_state_short_update_loongsonasx_(&state, data0_vec);
        sz_hash_state_short_update_loongsonasx_(&state, data1_vec);
        return sz_hash_state_short_finalize_loongsonasx_(&state, length);
    }
    else if (length <= 48) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_loongsonasx_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec;
        data0_vec.lsx = __lsx_vld(start, 0);
        data1_vec.lsx = __lsx_vld(start + 16, 0);
        data2_vec.lsx = __lsx_vld(start + length - 16, 0);
        sz_hash_shift_in_register_serial_(&data2_vec, (int)(48 - length));
        sz_hash_state_short_update_loongsonasx_(&state, data0_vec);
        sz_hash_state_short_update_loongsonasx_(&state, data1_vec);
        sz_hash_state_short_update_loongsonasx_(&state, data2_vec);
        return sz_hash_state_short_finalize_loongsonasx_(&state, length);
    }
    else if (length <= 64) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_loongsonasx_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec, data3_vec;
        data0_vec.lsx = __lsx_vld(start, 0);
        data1_vec.lsx = __lsx_vld(start + 16, 0);
        data2_vec.lsx = __lsx_vld(start + 32, 0);
        data3_vec.lsx = __lsx_vld(start + length - 16, 0);
        sz_hash_shift_in_register_serial_(&data3_vec, (int)(64 - length));
        sz_hash_state_short_update_loongsonasx_(&state, data0_vec);
        sz_hash_state_short_update_loongsonasx_(&state, data1_vec);
        sz_hash_state_short_update_loongsonasx_(&state, data2_vec);
        sz_hash_state_short_update_loongsonasx_(&state, data3_vec);
        return sz_hash_state_short_finalize_loongsonasx_(&state, length);
    }
    else {
        // The aligned twin gives the kernels aligned lane access; one-shot touches the packed type
        // only to reuse `init`, layout-locked by the `static_assert`s on `sz_hash_state_aligned_t`.
        sz_align_(64) sz_hash_state_aligned_t state;
        sz_hash_state_init_serial_((sz_hash_state_t *)&state, seed);

        // Absorb every full 64-byte block except the last; the final block, a full 64 or a partial
        // tail, stays buffered in `ins` for `sz_hash_state_finalize_loongsonasx_` to fold, the same
        // deferral the streaming path uses.
        for (; state.ins_length + 64 < length; state.ins_length += 64) {
            __lasx_xvst(__lasx_xvld(start + state.ins_length, 0), state.ins.u8s, 0);
            __lasx_xvst(__lasx_xvld(start + state.ins_length + 32, 0), state.ins.u8s + 32, 0);
            sz_hash_state_absorb_loongsonasx_(&state);
        }

        // Stage the final 1..64 bytes in a zeroed buffer for finalize to fold.
        __m256i const zero_u8x32 = __lasx_xvreplgr2vr_b(0);
        __lasx_xvst(zero_u8x32, state.ins.u8s, 0);
        __lasx_xvst(zero_u8x32, state.ins.u8s + 32, 0);
        for (sz_size_t byte_index = 0; state.ins_length < length; ++byte_index, ++state.ins_length)
            state.ins.u8s[byte_index] = (sz_u8_t)start[state.ins_length];
        return sz_hash_state_finalize_loongsonasx_(state);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API STRINGZILLA_NO_STACK_PROTECTOR_ sz_status_t sz_hash_loongsonasx(sz_cptr_t start, sz_size_t length,
                                                                                sz_u64_t seed, sz_u64_t *hash,
                                                                                sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_loongsonasx_(start, length, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_strings_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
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
        hashes[row] = sz_hash_loongsonasx_(views[row % sz_strings_block_views_k].start,
                                           views[row % sz_strings_block_views_k].length, seed);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_init_loongsonasx(sz_hash_state_t *state, sz_u64_t seed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_init_serial_(state, seed);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/** Loads the packed public state into the aligned internal twin (LASX: 2x @c __lasx_xvld
 *  per 64-byte field). */
STRINGZILLA_INLINE sz_hash_state_aligned_t sz_hash_state_load_loongsonasx_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state;
    __lasx_xvst(__lasx_xvld(packed->aes, 0), state.aes.u8s, 0);
    __lasx_xvst(__lasx_xvld(packed->aes + 32, 0), state.aes.u8s + 32, 0);
    __lasx_xvst(__lasx_xvld(packed->sum, 0), state.sum.u8s, 0);
    __lasx_xvst(__lasx_xvld(packed->sum + 32, 0), state.sum.u8s + 32, 0);
    __lasx_xvst(__lasx_xvld(packed->ins, 0), state.ins.u8s, 0);
    __lasx_xvst(__lasx_xvld(packed->ins + 32, 0), state.ins.u8s + 32, 0);
    sz_lsx_store128_(&state.key, sz_lsx_load128_(packed->key));
    state.ins_length = packed->ins_length;
    return state;
}

/** Stores the aligned internal twin back into the packed public state. */
STRINGZILLA_INLINE void sz_hash_state_store_loongsonasx_(sz_hash_state_t *packed,
                                                         sz_hash_state_aligned_t const *state) {
    __lasx_xvst(__lasx_xvld(state->aes.u8s, 0), packed->aes, 0);
    __lasx_xvst(__lasx_xvld(state->aes.u8s + 32, 0), packed->aes + 32, 0);
    __lasx_xvst(__lasx_xvld(state->sum.u8s, 0), packed->sum, 0);
    __lasx_xvst(__lasx_xvld(state->sum.u8s + 32, 0), packed->sum + 32, 0);
    __lasx_xvst(__lasx_xvld(state->ins.u8s, 0), packed->ins, 0);
    __lasx_xvst(__lasx_xvld(state->ins.u8s + 32, 0), packed->ins + 32, 0);
    sz_lsx_store128_(packed->key, state->key.lsx);
    packed->ins_length = state->ins_length;
}

/**
 *  @brief Absorbs the buffered 64-byte block into the aligned state (four 128-bit lanes), in place.
 *  @param[in,out] state Pointer to the aligned hash state whose @c ins lanes are consumed.
 */
STRINGZILLA_INLINE void sz_hash_state_absorb_loongsonasx_(sz_hash_state_aligned_t *state) {
    sz_u8_t const *shuffle = sz_hash_shuffle_u8x16x4_();
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_u128_vec_t *aes_vec = &state->aes.u128s[lane_index];
        sz_u128_vec_t *sum_vec = &state->sum.u128s[lane_index];
        sz_u128_vec_t const *ins_vec = &state->ins.u128s[lane_index];
        sz_lsx_store128_(aes_vec, sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(aes_vec), sz_lsx_load128_(ins_vec)));
        *sum_vec = sz_emulate_shuffle_epi8_serial_(*sum_vec, shuffle);
        sum_vec->u64s[0] += ins_vec->u64s[0], sum_vec->u64s[1] += ins_vec->u64s[1];
    }
}

/**
 *  @brief Finalizes the full 512-bit hash state and returns a 64-bit digest.
 *  @param[in] state The hash state, taken by value.
 *  @return 64-bit hash value derived by folding the four AES lanes together with the key.
 */
STRINGZILLA_INLINE sz_u64_t sz_hash_state_finalize_loongsonasx_(sz_hash_state_aligned_t state) {
    sz_u8_t const *shuffle = sz_hash_shuffle_u8x16x4_();
    sz_u128_vec_t key_with_length_vec;
    key_with_length_vec.u64s[0] = state.key.u64s[0] + state.ins_length;
    key_with_length_vec.u64s[1] = state.key.u64s[1];

    // Fold the deferred final block, still buffered in `ins` as a full 64 bytes or a zero-padded
    // tail, into each lane. Folding the last block here, rather than in `update`, lets both the
    // one-shot hash and the streaming digest defer it and share this single finalization.
    __m128i aes0_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&state.aes.u128s[0]),
                                                        sz_lsx_load128_(&state.ins.u128s[0]));
    __m128i aes1_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&state.aes.u128s[1]),
                                                        sz_lsx_load128_(&state.ins.u128s[1]));
    __m128i aes2_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&state.aes.u128s[2]),
                                                        sz_lsx_load128_(&state.ins.u128s[2]));
    __m128i aes3_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&state.aes.u128s[3]),
                                                        sz_lsx_load128_(&state.ins.u128s[3]));
    sz_u128_vec_t sum0_vec = sz_emulate_shuffle_epi8_serial_(state.sum.u128s[0], shuffle);
    sz_u128_vec_t sum1_vec = sz_emulate_shuffle_epi8_serial_(state.sum.u128s[1], shuffle);
    sz_u128_vec_t sum2_vec = sz_emulate_shuffle_epi8_serial_(state.sum.u128s[2], shuffle);
    sz_u128_vec_t sum3_vec = sz_emulate_shuffle_epi8_serial_(state.sum.u128s[3], shuffle);
    sum0_vec.u64s[0] += state.ins.u128s[0].u64s[0], sum0_vec.u64s[1] += state.ins.u128s[0].u64s[1];
    sum1_vec.u64s[0] += state.ins.u128s[1].u64s[0], sum1_vec.u64s[1] += state.ins.u128s[1].u64s[1];
    sum2_vec.u64s[0] += state.ins.u128s[2].u64s[0], sum2_vec.u64s[1] += state.ins.u128s[2].u64s[1];
    sum3_vec.u64s[0] += state.ins.u128s[3].u64s[0], sum3_vec.u64s[1] += state.ins.u128s[3].u64s[1];

    __m128i mixed0_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&sum0_vec), aes0_u8x16);
    __m128i mixed1_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&sum1_vec), aes1_u8x16);
    __m128i mixed2_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&sum2_vec), aes2_u8x16);
    __m128i mixed3_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&sum3_vec), aes3_u8x16);
    __m128i mixed01_u8x16 = sz_emulate_aesenc_loongsonasx_(mixed0_u8x16, mixed1_u8x16);
    __m128i mixed23_u8x16 = sz_emulate_aesenc_loongsonasx_(mixed2_u8x16, mixed3_u8x16);
    __m128i mixed_u8x16 = sz_emulate_aesenc_loongsonasx_(mixed01_u8x16, mixed23_u8x16);
    __m128i mixed_in_register_u8x16 = sz_emulate_aesenc_loongsonasx_(
        sz_emulate_aesenc_loongsonasx_(mixed_u8x16, sz_lsx_load128_(&key_with_length_vec)), mixed_u8x16);
    sz_u128_vec_t result_vec;
    sz_lsx_store128_(&result_vec, mixed_in_register_u8x16);
    return result_vec.u64s[0];
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_state_update_loongsonasx(sz_hash_state_t *packed, sz_cptr_t text, sz_size_t length,
                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Load the packed public state, at any alignment, into an aligned twin once, buffer and absorb
    // on it, then store it back.
    sz_hash_state_aligned_t state = sz_hash_state_load_loongsonasx_(packed);
    __m256i const zero_u8x32 = __lasx_xvreplgr2vr_b(0);
    while (length) {
        sz_size_t progress_in_block = state.ins_length % 64;
        // A full block from an earlier fill is still buffered: its absorption is deferred so
        // `digest` can choose the same minimal (<=64) / full (>64) path the one-shot `sz_hash`
        // would, keyed on the total length. Now that more bytes have arrived, that block is
        // interior - flush it and clear the buffer.
        if (progress_in_block == 0 && state.ins_length != 0) {
            sz_hash_state_absorb_loongsonasx_(&state);
            __lasx_xvst(zero_u8x32, state.ins.u8s, 0);
            __lasx_xvst(zero_u8x32, state.ins.u8s + 32, 0);
        }
        sz_size_t to_copy = sz_min_of_two(length, 64 - progress_in_block);
        state.ins_length += to_copy;
        length -= to_copy;
        // Append to the internal buffer; the block that exactly fills it stays deferred, as above.
        while (to_copy--) state.ins.u8s[progress_in_block++] = (sz_u8_t)*text++;
    }
    sz_hash_state_store_loongsonasx_(packed, &state);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE sz_u64_t sz_hash_state_digest_loongsonasx_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state = sz_hash_state_load_loongsonasx_(packed);
    sz_size_t length = state.ins_length;
    // Inputs longer than one block fold through the full four-lane state. The deferred final block
    // is still buffered in `ins`, and `sz_hash_state_finalize_loongsonasx_` folds it, reproducing
    // the one-shot hash exactly.
    if (length > 64) return sz_hash_state_finalize_loongsonasx_(state);

    // Switch back to a smaller "short" state for small inputs, reading the aligned twin's lanes.
    sz_hash_state_aligned_for_short_t minimal_state;
    minimal_state.key = state.key;
    minimal_state.aes = state.aes.u128s[0];
    minimal_state.sum = state.sum.u128s[0];
    if (length <= 16) {
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[0]);
        return sz_hash_state_short_finalize_loongsonasx_(&minimal_state, length);
    }
    else if (length <= 32) {
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[1]);
        return sz_hash_state_short_finalize_loongsonasx_(&minimal_state, length);
    }
    else if (length <= 48) {
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[2]);
        return sz_hash_state_short_finalize_loongsonasx_(&minimal_state, length);
    }
    else {
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[2]);
        sz_hash_state_short_update_loongsonasx_(&minimal_state, state.ins.u128s[3]);
        return sz_hash_state_short_finalize_loongsonasx_(&minimal_state, length);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_state_digest_loongsonasx(sz_hash_state_t const *packed, sz_u64_t *hash,
                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_state_digest_loongsonasx_(packed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_fill_random_loongsonasx(sz_ptr_t target, sz_size_t length, sz_u64_t nonce,
                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u64_t const *pi_constants = sz_hash_pi_constants_();
    sz_u128_vec_t input_vec, pi_vec, key_vec, generated_vec;
    for (sz_size_t lane_index = 0; length; ++lane_index) {
        input_vec.u64s[0] = input_vec.u64s[1] = nonce + lane_index;
        pi_vec.u64s[0] = pi_constants[(lane_index % 4) * 2];
        pi_vec.u64s[1] = pi_constants[(lane_index % 4) * 2 + 1];
        key_vec.u64s[0] = nonce ^ pi_vec.u64s[0];
        key_vec.u64s[1] = nonce ^ pi_vec.u64s[1];
        __m128i gen_u8x16 = sz_emulate_aesenc_loongsonasx_(sz_lsx_load128_(&input_vec), sz_lsx_load128_(&key_vec));
        sz_lsx_store128_(&generated_vec, gen_u8x16);
        for (sz_size_t byte_index = 0; byte_index < 16 && length; ++byte_index, --length)
            *target++ = generated_vec.u8s[byte_index];
    }
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/*  SHA-256 with a SIMD-vectorized message schedule.
 *
 *  The compression rounds are inherently sequential (each updates `a..h` from the previous
 *  round), so for a single message they cannot be vectorized — that part stays scalar and
 *  identical to the serial reference. The @b message @b schedule, however, is a fixed recurrence
 *  we can compute four words at a time in 128-bit LSX lanes:
 *  `W[t] = sigma1(W[t-2]) + W[t-7] + sigma0(W[t-15]) + W[t-16]`. Within a group of four,
 *  `W[t+2]` and `W[t+3]` depend on `W[t]`/`W[t+1]` produced by the same group, so we finish in
 *  two steps. There is no SHA hardware on LoongArch, unlike x86 SHA-NI or Arm @c sha256h; this
 *  is a pure-SIMD-ALU acceleration.
 *
 *  The schedule follows FIPS 180-4 and mirrors the standard SIMD message-schedule
 *  decomposition of J. Guilford et al., "Fast SHA-256 Implementations on Intel Architecture
 *  Processors". It is validated against the byte-exact oracle
 *  @c sz_sha256_process_blocks_serial_ in `hash/serial.h`. */

/** Lane-wise SHA-256 lowercase-sigma0: <tt>ROTR(x,7) ^ ROTR(x,18) ^ SHR(x,3)</tt> over 4x u32. */
STRINGZILLA_INLINE __m128i sz_sha256_sigma0_lower_loongsonasx_(__m128i words_u32x4) {
    return __lsx_vxor_v(__lsx_vxor_v(__lsx_vrotri_w(words_u32x4, 7), __lsx_vrotri_w(words_u32x4, 18)),
                        __lsx_vsrli_w(words_u32x4, 3));
}

/** Lane-wise SHA-256 lowercase-sigma1: <tt>ROTR(x,17) ^ ROTR(x,19) ^ SHR(x,10)</tt> over 4x u32. */
STRINGZILLA_INLINE __m128i sz_sha256_sigma1_lower_loongsonasx_(__m128i words_u32x4) {
    return __lsx_vxor_v(__lsx_vxor_v(__lsx_vrotri_w(words_u32x4, 17), __lsx_vrotri_w(words_u32x4, 19)),
                        __lsx_vsrli_w(words_u32x4, 10));
}

STRINGZILLA_INLINE void sz_sha256_process_blocks_loongsonasx_(sz_u32_t hash[sz_at_least_(8)], sz_u8_t const *blocks,
                                                              sz_size_t blocks_count) {
    sz_u32_t const *round_constants = sz_sha256_round_constants_();
    sz_align_(16) sz_u32_t message_schedule[64];

    // Load W[0..15], byte-reversing each big-endian 4-byte group with one `vshuf_b` per 16 bytes.
    static
        sz_align_(16) sz_u8_t const byte_reverse_indices[16] = {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12};
    __m128i byte_reverse_u8x16 = __lsx_vld(byte_reverse_indices, 0);
    __m128i const low_pair_mask_u32x4 = __lsx_vinsgr2vr_d(__lsx_vreplgr2vr_d(-1), 0, 1); // [~0, ~0, 0, 0]
    for (; blocks_count; --blocks_count, blocks += STRINGZILLA_SHA256_BLOCK_LENGTH) {
        for (sz_size_t group_index = 0; group_index < 4; ++group_index) {
            __m128i raw_u8x16 = __lsx_vld(blocks + group_index * 16, 0);
            __lsx_vst(__lsx_vshuf_b(raw_u8x16, raw_u8x16, byte_reverse_u8x16), &message_schedule[group_index * 4], 0);
        }

        // Expand W[16..63] four lanes at a time. `low_pair_mask` keeps lanes 0,1 and zeroes the
        // others, so `sigma1` of the not-yet-computed high pair contributes nothing in step one.
        for (sz_size_t word_index = 16; word_index < 64; word_index += 4) {
            __m128i window_16_u32x4 = __lsx_vld(&message_schedule[word_index - 16], 0); // W[t-16 .. t-13]
            __m128i window_15_u32x4 = __lsx_vld(&message_schedule[word_index - 15], 0); // W[t-15 .. t-12]
            __m128i window_7_u32x4 = __lsx_vld(&message_schedule[word_index - 7], 0);   // W[t-7  .. t-4]
            __m128i base_u32x4 = __lsx_vadd_w(
                __lsx_vadd_w(window_16_u32x4, sz_sha256_sigma0_lower_loongsonasx_(window_15_u32x4)), window_7_u32x4);
            // Step 1: sigma1 of [W[t-2], W[t-1], 0, 0] finalizes lanes 0,1 (W[t], W[t+1]).
            __m128i prev_pair_u32x4 = __lsx_vand_v(__lsx_vld(&message_schedule[word_index - 2], 0),
                                                   low_pair_mask_u32x4);
            __m128i schedule_u32x4 = __lsx_vadd_w(base_u32x4, sz_sha256_sigma1_lower_loongsonasx_(prev_pair_u32x4));
            // Step 2: shift the fresh low pair up, adding its sigma1 to finish W[t+2..t+3].
            __m128i new_pair_u32x4 = __lsx_vbsll_v(schedule_u32x4, 8); // [0, 0, W[t], W[t+1]]
            schedule_u32x4 = __lsx_vadd_w(schedule_u32x4, sz_sha256_sigma1_lower_loongsonasx_(new_pair_u32x4));
            __lsx_vst(schedule_u32x4, &message_schedule[word_index], 0);
        }

        // Scalar compression — sequential, identical to `sz_sha256_process_blocks_serial_`.
        sz_u32_t a = hash[0], b = hash[1], c = hash[2], d = hash[3];
        sz_u32_t e = hash[4], f = hash[5], g = hash[6], h = hash[7], temp1, temp2;
        for (sz_size_t round_index = 0; round_index < 64; ++round_index) {
            temp1 = h + sz_sha256_sigma1_(e) + sz_sha256_ch_(e, f, g) + round_constants[round_index] +
                    message_schedule[round_index];
            temp2 = sz_sha256_sigma0_(a) + sz_sha256_maj_(a, b, c);
            h = g, g = f, f = e;
            e = d + temp1;
            d = c, c = b, b = a;
            a = temp1 + temp2;
        }
        hash[0] += a, hash[1] += b, hash[2] += c, hash[3] += d;
        hash[4] += e, hash[5] += f, hash[6] += g, hash[7] += h;
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_sha256_state_init_loongsonasx(sz_sha256_state_t *state, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_init_serial_(state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_state_update_loongsonasx(sz_sha256_state_t *state_ptr, sz_cptr_t text,
                                                               sz_size_t length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u8_t const *input = (sz_u8_t const *)text;
    if (!length) return sz_success_k; // The text may be null
    state_ptr->total_length += length;

    // Only a caller streaming in pieces leaves a block pending
    if (state_ptr->block_length) {
        sz_size_t const buffered = state_ptr->block_length;
        sz_size_t const head_length = sz_min_of_two(STRINGZILLA_SHA256_BLOCK_LENGTH - buffered, length);
        for (sz_size_t byte_index = 0; byte_index != head_length; ++byte_index)
            state_ptr->block[buffered + byte_index] = input[byte_index];
        state_ptr->block_length = (sz_u8_t)(buffered + head_length);
        input += head_length, length -= head_length;
        if (state_ptr->block_length != STRINGZILLA_SHA256_BLOCK_LENGTH) return sz_success_k;
        sz_sha256_process_blocks_loongsonasx_(state_ptr->hash, state_ptr->block, 1);
    }

    sz_size_t const blocks_count = length / STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const tail_length = length % STRINGZILLA_SHA256_BLOCK_LENGTH;
    if (blocks_count) sz_sha256_process_blocks_loongsonasx_(state_ptr->hash, input, blocks_count);

    // Whole lanes, as the digest reads them back as lanes and byte stores would stall each read
    __m128i tail_u8x16[4];
    sz_load_block_loongsonasx_((sz_cptr_t)input + length - tail_length, tail_length, tail_u8x16);
    __lsx_vst(tail_u8x16[0], &state_ptr->block[0], 0);
    __lsx_vst(tail_u8x16[1], &state_ptr->block[16], 0);
    __lsx_vst(tail_u8x16[2], &state_ptr->block[32], 0);
    __lsx_vst(tail_u8x16[3], &state_ptr->block[48], 0);
    state_ptr->block_length = (sz_u8_t)tail_length;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_state_digest_loongsonasx(
    sz_sha256_state_t const *state_ptr, sz_u8_t digest[sz_at_least_(STRINGZILLA_SHA256_DIGEST_LENGTH)],
    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    static sz_align_(16) sz_u8_t const offsets[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    // From the total, as compilers read the one-byte `block_length` wider than its store and stall
    sz_size_t const buffered = (sz_size_t)(state_ptr->total_length % STRINGZILLA_SHA256_BLOCK_LENGTH);
    sz_size_t const blocks_count = buffered < STRINGZILLA_SHA256_BLOCK_LENGTH - 8 ? 1 : 2;
    __m128i const buffered_u8x16 = __lsx_vreplgr2vr_b((int)buffered);
    __m128i const terminator_u8x16 = __lsx_vreplgr2vr_b(0x80);
    __m128i const length_u64x2 = __lsx_vinsgr2vr_d(__lsx_vldi(0),
                                                   (long int)sz_u64_bytes_reverse(state_ptr->total_length * 8), 1);

    // Whole lanes, as the schedule reads them back as lanes and byte stores would stall each read
    __m128i staged_u8x16[8];
    __m128i offsets_u8x16 = __lsx_vld(offsets, 0);
    for (sz_size_t lane = 0; lane != 4; ++lane) {
        __m128i const block_u8x16 = __lsx_vld(&state_ptr->block[lane * 16], 0);
        staged_u8x16[lane] = __lsx_vor_v(__lsx_vand_v(block_u8x16, __lsx_vslt_bu(offsets_u8x16, buffered_u8x16)),
                                         __lsx_vand_v(terminator_u8x16, __lsx_vseq_b(offsets_u8x16, buffered_u8x16)));
        staged_u8x16[lane + 4] = __lsx_vldi(0);
        offsets_u8x16 = __lsx_vaddi_bu(offsets_u8x16, 16);
    }
    staged_u8x16[blocks_count * 4 - 1] = __lsx_vor_v(staged_u8x16[blocks_count * 4 - 1], length_u64x2);

    sz_align_(16) sz_u32_t hash[8];
    __lsx_vst(__lsx_vld(&state_ptr->hash[0], 0), &hash[0], 0);
    __lsx_vst(__lsx_vld(&state_ptr->hash[4], 0), &hash[4], 0);
    sz_sha256_process_blocks_loongsonasx_(hash, (sz_u8_t const *)staged_u8x16, blocks_count);

    // Produce the final hash digest in big-endian format
    __lsx_vst(__lsx_vshuf4i_b(__lsx_vld(&hash[0], 0), 0x1B), &digest[0], 0);
    __lsx_vst(__lsx_vshuf4i_b(__lsx_vld(&hash[4], 0), 0x1B), &digest[16], 0);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_LOONGSONASX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_
#endif // STRINGZILLA_ARCH_LOONGARCH64_

#endif // STRINGZILLA_HASH_LOONGSONASX_H_
