/**
 *  @file include/stringzilla/cipher/serial.h
 *  @author Ash Vardanian
 *  @date August 4, 2026
 *  @brief Serial (scalar) backend for AES-256 encryption in counter and Galois/counter modes.
 *
 *  @sa c/stringzilla/cipher.h
 */
#ifndef STRINGZILLA_CIPHER_SERIAL_H_
#define STRINGZILLA_CIPHER_SERIAL_H_

#include "stringzilla/types.h" // `sz_u32_t`

#ifdef __cplusplus
extern "C" {
#endif

/*  Optimize this tier for size. No amount of unrolling makes a scalar round function competitive
 *  with AES instructions, and the bit-sliced one here runs no faster unrolled, so what compilers
 *  widen it into is pure footprint. The scope is exact: the annotation reaches functions alone,
 *  leaving the types untouched, and neither compiler moves a byte of the vector backends that
 *  include these functions. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif

/*  This backend exists so every target has a correct implementation, and so the vector backends
 *  have a reference to be differentiated against. It is not the fast path anywhere.
 *
 *  It is, however, the only path on targets without AES instructions, so it handles live keys and
 *  plaintext and must not index memory or branch on either. A table-driven substitution box would
 *  leak every byte it reads through the cache, so the box is a Boolean circuit evaluated over bit
 *  planes instead. The Galois hash follows suit with a carry-less multiply from masked integer
 *  products: its subkey is derived from the key, so a subkey-indexed table would leak it. */

/**
 *  @brief Which buffer the Galois hash absorbs, for the one transform both directions share.
 *
 *  It is internal vocabulary, absent from every public signature, so it lives here, not in the hub.
 *
 *  @sa sz_aes256_gcm_encryptor_t, sz_aes256_gcm_decryptor_t.
 */
typedef enum sz_aes256_gcm_direction_t {

    /** The hash absorbs the transformed bytes, which are the output. */
    sz_aes256_gcm_encrypting_k = 0,

    /** The hash absorbs the untransformed bytes, which are the input. */
    sz_aes256_gcm_decrypting_k = 1,
} sz_aes256_gcm_direction_t;

#pragma region Substitution Box

/**
 *  @brief Transposes the 8×8 bit matrix whose rows are the bytes of @p value.
 *  @return The matrix with bit @b k of byte @b j moved to bit @b j of byte @b k.
 *
 *  Three rounds swap the off-diagonal blocks of one, two and four bits, so it is its own inverse.
 */
STRINGZILLA_INLINE sz_u64_t sz_aes256_bits_transpose_serial_(sz_u64_t value) {
    sz_u64_t swapped;
    swapped = (value ^ (value >> 7)) & 0x00AA00AA00AA00AAull;
    value ^= swapped ^ (swapped << 7);
    swapped = (value ^ (value >> 14)) & 0x0000CCCC0000CCCCull;
    value ^= swapped ^ (swapped << 14);
    swapped = (value ^ (value >> 28)) & 0x00000000F0F0F0F0ull;
    value ^= swapped ^ (swapped << 28);
    return value;
}

/**
 *  @brief Spreads up to sixteen bytes across the eight bit planes the circuits below work on.
 *  @param[in] low_half Bytes zero to seven, byte zero in the least significant position.
 *  @param[in] high_half Bytes eight to fifteen, in the same order.
 *  @param[out] planes Plane @b k receives bit @b k of byte @b i at its own bit @b i.
 */
STRINGZILLA_INLINE void sz_aes256_planes_load_serial_(sz_u64_t low_half, sz_u64_t high_half, sz_u32_t *planes) {
    sz_u64_t const low_transposed = sz_aes256_bits_transpose_serial_(low_half);
    sz_u64_t const high_transposed = sz_aes256_bits_transpose_serial_(high_half);
    for (sz_size_t bit_index = 0; bit_index != 8; ++bit_index)
        planes[bit_index] = (sz_u32_t)((low_transposed >> (bit_index * 8)) & 0xFFu) |
                            ((sz_u32_t)((high_transposed >> (bit_index * 8)) & 0xFFu) << 8);
}

/** Gathers the bit planes back into bytes, the inverse of @c sz_aes256_planes_load_serial_. */
STRINGZILLA_INLINE void sz_aes256_planes_store_serial_(sz_u32_t const *planes, sz_u64_t *low_half,
                                                       sz_u64_t *high_half) {
    sz_u64_t low_transposed = 0, high_transposed = 0;
    for (sz_size_t bit_index = 0; bit_index != 8; ++bit_index) {
        low_transposed |= (sz_u64_t)(planes[bit_index] & 0xFFu) << (bit_index * 8);
        high_transposed |= (sz_u64_t)((planes[bit_index] >> 8) & 0xFFu) << (bit_index * 8);
    }
    *low_half = sz_aes256_bits_transpose_serial_(low_transposed);
    *high_half = sz_aes256_bits_transpose_serial_(high_transposed);
}

/**
 *  @brief Applies the substitution box of FIPS 197 to every byte held in the bit planes at once.
 *  @param[in,out] planes Eight bit planes, plane zero the least significant bit of each byte.
 *
 *  Evaluates the circuit of Boyar and Peralta, "A New Combinational Logic Minimization Technique
 *  with Applications to Cryptology", in three layers: a linear map in, the inversion's AND gates,
 *  and a linear map out with the affine constant. Every gate is a word-wide logic operation, so no
 *  byte ever becomes an address. The wire names are the paper's, which keeps the body checkable
 *  against it line by line. Bits above the sixteenth pick up garbage from the complemented
 *  outputs, which every consumer masks away.
 */
STRINGZILLA_INLINE void sz_aes256_planes_substitute_serial_(sz_u32_t *planes) {
    sz_u32_t const x0 = planes[7], x1 = planes[6], x2 = planes[5], x3 = planes[4];
    sz_u32_t const x4 = planes[3], x5 = planes[2], x6 = planes[1], x7 = planes[0];

    sz_u32_t const y14 = x3 ^ x5, y13 = x0 ^ x6, y9 = x0 ^ x3, y8 = x0 ^ x5;
    sz_u32_t const t0 = x1 ^ x2;
    sz_u32_t const y1 = t0 ^ x7, y4 = y1 ^ x3, y12 = y13 ^ y14;
    sz_u32_t const y2 = y1 ^ x0, y5 = y1 ^ x6;
    sz_u32_t const y3 = y5 ^ y8;
    sz_u32_t const t1 = x4 ^ y12;
    sz_u32_t const y15 = t1 ^ x5, y20 = t1 ^ x1;
    sz_u32_t const y6 = y15 ^ x7, y10 = y15 ^ t0, y11 = y20 ^ y9;
    sz_u32_t const y7 = x7 ^ y11, y17 = y10 ^ y11, y19 = y10 ^ y8, y16 = t0 ^ y11;
    sz_u32_t const y21 = y13 ^ y16, y18 = x0 ^ y16;

    sz_u32_t const t2 = y12 & y15, t3 = y3 & y6, t5 = y4 & x7, t7 = y13 & y16, t8 = y5 & y1;
    sz_u32_t const t10 = y2 & y7, t12 = y9 & y11, t13 = y14 & y17, t15 = y8 & y10;
    sz_u32_t const t4 = t3 ^ t2, t6 = t5 ^ t2, t9 = t8 ^ t7, t11 = t10 ^ t7;
    sz_u32_t const t14 = t13 ^ t12, t16 = t15 ^ t12;
    sz_u32_t const t17 = t4 ^ t14, t18 = t6 ^ t16, t19 = t9 ^ t14, t20 = t11 ^ t16;
    sz_u32_t const t21 = t17 ^ y20, t22 = t18 ^ y19, t23 = t19 ^ y21, t24 = t20 ^ y18;
    sz_u32_t const t25 = t21 ^ t22, t26 = t21 & t23;
    sz_u32_t const t27 = t24 ^ t26, t31 = t22 ^ t26, t30 = t23 ^ t24;
    sz_u32_t const t28 = t25 & t27, t32 = t31 & t30;
    sz_u32_t const t29 = t28 ^ t22, t33 = t32 ^ t24;
    sz_u32_t const t34 = t23 ^ t33, t35 = t27 ^ t33;
    sz_u32_t const t36 = t24 & t35;
    sz_u32_t const t37 = t36 ^ t34, t38 = t27 ^ t36;
    sz_u32_t const t39 = t29 & t38;
    sz_u32_t const t40 = t25 ^ t39;
    sz_u32_t const t41 = t40 ^ t37, t42 = t29 ^ t33, t43 = t29 ^ t40, t44 = t33 ^ t37;
    sz_u32_t const t45 = t42 ^ t41;
    sz_u32_t const z0 = t44 & y15, z1 = t37 & y6, z2 = t33 & x7, z3 = t43 & y16, z4 = t40 & y1, z5 = t29 & y7;
    sz_u32_t const z6 = t42 & y11, z7 = t45 & y17, z8 = t41 & y10, z9 = t44 & y12, z10 = t37 & y3, z11 = t33 & y4;
    sz_u32_t const z12 = t43 & y13, z13 = t40 & y5, z14 = t29 & y2, z15 = t42 & y9, z16 = t45 & y14, z17 = t41 & y8;

    sz_u32_t const t46 = z15 ^ z16, t47 = z10 ^ z11, t48 = z5 ^ z13, t49 = z9 ^ z10, t50 = z2 ^ z12;
    sz_u32_t const t51 = z2 ^ z5, t52 = z7 ^ z8, t53 = z0 ^ z3, t54 = z6 ^ z7, t55 = z16 ^ z17;
    sz_u32_t const t56 = z12 ^ t48, t57 = t50 ^ t53, t58 = z4 ^ t46, t59 = z3 ^ t54;
    sz_u32_t const t60 = t46 ^ t57, t61 = z14 ^ t57, t62 = t52 ^ t58, t63 = t49 ^ t58, t64 = z4 ^ t59;
    sz_u32_t const t65 = t61 ^ t62, t66 = z1 ^ t63;
    sz_u32_t const t67 = t64 ^ t65;
    sz_u32_t const s3 = t53 ^ t66;
    planes[7] = t59 ^ t63;
    planes[6] = t64 ^ ~s3;
    planes[5] = t55 ^ ~t67;
    planes[4] = s3;
    planes[3] = t51 ^ t66;
    planes[2] = t47 ^ t65;
    planes[1] = t56 ^ ~t62;
    planes[0] = t48 ^ ~t60;
}

#pragma endregion Substitution Box

#pragma region Key Schedule

/**
 *  @brief Packs four schedule bytes into one word, byte zero in the least significant position.
 *  @return The packed word.
 *
 *  FIPS 197 writes a key-schedule word as the byte quadruple @b (a0,a1,a2,a3).
 */
STRINGZILLA_INLINE sz_u32_t sz_aes256_word_pack_serial_(sz_u8_t const *bytes) {
    return (sz_u32_t)bytes[0] | ((sz_u32_t)bytes[1] << 8) | ((sz_u32_t)bytes[2] << 16) | ((sz_u32_t)bytes[3] << 24);
}

/** Substitutes every byte of a schedule word through the substitution box. */
STRINGZILLA_INLINE sz_u32_t sz_aes256_word_substitute_serial_(sz_u32_t word) {
    sz_u32_t planes[8];
    sz_u64_t low_half, high_half;
    sz_aes256_planes_load_serial_(word, 0, planes);
    sz_aes256_planes_substitute_serial_(planes);
    sz_aes256_planes_store_serial_(planes, &low_half, &high_half);
    return (sz_u32_t)low_half;
}

/** Rotates a schedule word so @b (a0,a1,a2,a3) becomes @b (a1,a2,a3,a0). */
STRINGZILLA_INLINE sz_u32_t sz_aes256_word_rotate_serial_(sz_u32_t word) { return (word >> 8) | (word << 24); }

STRINGZILLA_INLINE void sz_aes256_key_init_serial_(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)]) {
    static sz_u8_t const round_constants[7] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40};
    sz_size_t word_index = 0;
    for (; word_index != 8; ++word_index)
        key->round_keys[word_index] = sz_aes256_word_pack_serial_(secret + word_index * 4);
    for (; word_index != STRINGZILLA_AES256_ROUND_KEYS; ++word_index) {
        sz_u32_t carried_word = key->round_keys[word_index - 1];
        if ((word_index & 7) == 0) {
            carried_word = sz_aes256_word_substitute_serial_(sz_aes256_word_rotate_serial_(carried_word));
            carried_word ^= (sz_u32_t)round_constants[(word_index >> 3) - 1];
        }
        else if ((word_index & 7) == 4) { carried_word = sz_aes256_word_substitute_serial_(carried_word); }
        key->round_keys[word_index] = key->round_keys[word_index - 8] ^ carried_word;
    }
}

#pragma endregion Key Schedule

#pragma region Block Encryption

/**
 *  @brief Applies @c SubBytes and @c ShiftRows to a block held as bit planes.
 *  @param[in,out] planes The block's eight bit planes, bit @b i of each standing for byte @b i.
 *
 *  Byte @b i sits in row <tt>i % 4</tt> and column <tt>i / 4</tt>, so row @b r owns every fourth bit
 *  from bit @b r, and shifting it by @b r columns rotates those bits by <tt>4 × r</tt> places.
 */
STRINGZILLA_INLINE void sz_aes256_substitute_and_shift_serial_(sz_u32_t *planes) {
    sz_aes256_planes_substitute_serial_(planes);
    for (sz_size_t bit_index = 0; bit_index != 8; ++bit_index) {
        sz_u32_t const plane = planes[bit_index];
        planes[bit_index] = (plane & 0x1111u) |                                    //
                            ((plane >> 4) & 0x0222u) | ((plane << 12) & 0x2000u) | //
                            ((plane >> 8) & 0x0044u) | ((plane << 8) & 0x4400u) |  //
                            ((plane >> 12) & 0x0008u) | ((plane << 4) & 0x8880u);
    }
}

/**
 *  @brief Applies @c MixColumns to a block held as bit planes.
 *  @param[in,out] planes The block's eight bit planes, bit @b i of each standing for byte @b i.
 *
 *  Each output byte is <tt>2a ⊕ 3b ⊕ c ⊕ d</tt> over its column read downward from its own row,
 *  which regroups as <tt>a ⊕ (a ⊕ b ⊕ c ⊕ d) ⊕ 2(a ⊕ b)</tt>. Doubling moves each plane up by one
 *  and folds the plane that overflows back in under the reduction polynomial's taps, @c 0x1B.
 */
STRINGZILLA_INLINE void sz_aes256_mix_columns_serial_(sz_u32_t *planes) {
    sz_u32_t neighbour_sums[8], parities[8];
    sz_size_t bit_index;
    for (bit_index = 0; bit_index != 8; ++bit_index) {
        sz_u32_t const plane = planes[bit_index];
        sz_u32_t const neighbour_sum = plane ^ ((plane >> 1) & 0x7777u) ^ ((plane << 3) & 0x8888u);
        neighbour_sums[bit_index] = neighbour_sum;
        parities[bit_index] = neighbour_sum ^ ((neighbour_sum >> 2) & 0x3333u) ^ ((neighbour_sum << 2) & 0xCCCCu);
    }
    for (bit_index = 7; bit_index != 0; --bit_index)
        planes[bit_index] ^= parities[bit_index] ^ neighbour_sums[bit_index - 1];
    planes[0] ^= parities[0] ^ neighbour_sums[7];
    planes[1] ^= neighbour_sums[7];
    planes[3] ^= neighbour_sums[7];
    planes[4] ^= neighbour_sums[7];
}

/** Adds the round key at @p round_index to a block held as bit planes. */
STRINGZILLA_INLINE void sz_aes256_round_key_add_serial_(sz_u32_t *planes, sz_aes256_key_t const *key,
                                                        sz_size_t round_index) {
    sz_u32_t const *round_key = key->round_keys + round_index * 4;
    sz_u32_t round_key_planes[8];
    sz_aes256_planes_load_serial_((sz_u64_t)round_key[0] | ((sz_u64_t)round_key[1] << 32),
                                  (sz_u64_t)round_key[2] | ((sz_u64_t)round_key[3] << 32), round_key_planes);
    for (sz_size_t bit_index = 0; bit_index != 8; ++bit_index) planes[bit_index] ^= round_key_planes[bit_index];
}

/**
 *  @brief Encrypts one 16-byte block with the expanded schedule.
 *  @param[in] key The expanded schedule.
 *  @param[in] block The 16 plaintext bytes.
 *  @param[out] output Receives the 16 ciphertext bytes; may alias @p block.
 */
STRINGZILLA_INLINE void sz_aes256_block_encrypt_serial_(sz_aes256_key_t const *key, sz_u8_t const *block,
                                                        sz_u8_t *output) {
    sz_u32_t planes[8];
    sz_u64_t low_half, high_half;
    sz_size_t round_index, byte_index;

    low_half = (sz_u64_t)(sz_aes256_word_pack_serial_(block) ^ key->round_keys[0]) |
               ((sz_u64_t)(sz_aes256_word_pack_serial_(block + 4) ^ key->round_keys[1]) << 32);
    high_half = (sz_u64_t)(sz_aes256_word_pack_serial_(block + 8) ^ key->round_keys[2]) |
                ((sz_u64_t)(sz_aes256_word_pack_serial_(block + 12) ^ key->round_keys[3]) << 32);
    sz_aes256_planes_load_serial_(low_half, high_half, planes);

    for (round_index = 1; round_index != 14; ++round_index) {
        sz_aes256_substitute_and_shift_serial_(planes);
        sz_aes256_mix_columns_serial_(planes);
        sz_aes256_round_key_add_serial_(planes, key, round_index);
    }

    sz_aes256_substitute_and_shift_serial_(planes);
    sz_aes256_round_key_add_serial_(planes, key, 14);
    sz_aes256_planes_store_serial_(planes, &low_half, &high_half);
    for (byte_index = 0; byte_index != 8; ++byte_index) {
        output[byte_index] = (sz_u8_t)(low_half >> (byte_index * 8));
        output[byte_index + 8] = (sz_u8_t)(high_half >> (byte_index * 8));
    }
}

#pragma endregion Block Encryption

#pragma region Counter Mode

/** Builds the counter block for a given block index: the nonce then a big-endian 32-bit counter. */
STRINGZILLA_INLINE void sz_aes256_counter_block_serial_(sz_u8_t const *nonce, sz_u32_t block_index, sz_u8_t *block) {
    for (sz_size_t byte_index = 0; byte_index != 12; ++byte_index) block[byte_index] = nonce[byte_index];
    block[12] = (sz_u8_t)(block_index >> 24);
    block[13] = (sz_u8_t)(block_index >> 16);
    block[14] = (sz_u8_t)(block_index >> 8);
    block[15] = (sz_u8_t)(block_index >> 0);
}

/**
 *  @brief Carries the block index past its 32 bits into the nonce, as if one 128-bit counter.
 *  @param[out] carried_nonce Receives the nonce of the block at @p byte_offset.
 *  @return How many of the @p length bytes come before the next carry.
 */
STRINGZILLA_INLINE sz_size_t sz_aes256_ctr_carry_(sz_u8_t const *nonce, sz_u64_t byte_offset, sz_size_t length,
                                                  sz_u8_t *carried_nonce) {
    sz_u64_t const capacity = (sz_u64_t)1 << 36;
    sz_u64_t const reach = capacity - byte_offset % capacity;
    sz_u64_t carry = byte_offset / capacity;
    for (sz_size_t byte_index = 12; byte_index-- != 0; carry >>= 8) {
        carry += nonce[byte_index];
        carried_nonce[byte_index] = (sz_u8_t)carry;
    }
    return length < reach ? length : (sz_size_t)reach;
}

#pragma endregion Counter Mode

#pragma region Galois Hashing

/**
 *  @brief Multiplies two polynomials over GF(2) of degree below 64, keeping the low 64 bits.
 *
 *  Each product keeps every fourth bit. A sixteen-term coefficient carries past bit 63,
 *  and smaller carries stay in the bits discarded by the masks.
 *  Constant-time operation requires operand-independent integer multiplication.
 */
STRINGZILLA_INLINE sz_u64_t sz_ghash_carryless_multiply_serial_(sz_u64_t first, sz_u64_t second) {
    sz_u64_t const comb = 0x1111111111111111ull;
    sz_u64_t const first0 = first & comb, first1 = first & (comb << 1);
    sz_u64_t const first2 = first & (comb << 2), first3 = first & (comb << 3);
    sz_u64_t const second0 = second & comb, second1 = second & (comb << 1);
    sz_u64_t const second2 = second & (comb << 2), second3 = second & (comb << 3);
    sz_u64_t const product0 = (first0 * second0) ^ (first1 * second3) ^ (first2 * second2) ^ (first3 * second1);
    sz_u64_t const product1 = (first0 * second1) ^ (first1 * second0) ^ (first2 * second3) ^ (first3 * second2);
    sz_u64_t const product2 = (first0 * second2) ^ (first1 * second1) ^ (first2 * second0) ^ (first3 * second3);
    sz_u64_t const product3 = (first0 * second3) ^ (first1 * second2) ^ (first2 * second1) ^ (first3 * second0);
    return (product0 & comb) | (product1 & (comb << 1)) | (product2 & (comb << 2)) | (product3 & (comb << 3));
}

/**
 *  @brief Multiplies two polynomials over GF(2) of degree below 64, keeping the high product bits.
 *
 *  Reversing both operands reverses their 127-bit product, which brings its high half down into the
 *  bits @c sz_ghash_carryless_multiply_serial_ keeps.
 */
STRINGZILLA_INLINE sz_u64_t sz_ghash_carryless_multiply_high_serial_(sz_u64_t first, sz_u64_t second) {
    sz_u64_t const reversed_product = sz_ghash_carryless_multiply_serial_(sz_u64_bits_reverse(first),
                                                                          sz_u64_bits_reverse(second));
    return sz_u64_bits_reverse(reversed_product) >> 1;
}

/**
 *  @brief Multiplies @p accumulator by @p subkey in the Galois field the tag is built over.
 *  @param[in,out] accumulator The running hash, replaced by the product.
 *  @param[in] subkey One of the precomputed powers of the hash subkey.
 *
 *  Read big-endian, a block is its polynomial bit-reflected: the leading bit is the constant term.
 *  Products of reflected operands come out reflected one place short, hence the shift by one, and
 *  the reduction by x¹²⁸ + x⁷ + x² + x + 1 then folds each high word down with right shifts.
 */
STRINGZILLA_INLINE void sz_ghash_multiply_serial_(sz_u8_t *accumulator, sz_u8_t const *subkey) {
    sz_u64_t leading = 0, trailing = 0, subkey_leading = 0, subkey_trailing = 0;
    sz_u64_t mixed, subkey_mixed, middle_low, middle_high, words[4];
    sz_size_t byte_index;
    for (byte_index = 0; byte_index != 8; ++byte_index) {
        leading = (leading << 8) | accumulator[byte_index];
        trailing = (trailing << 8) | accumulator[byte_index + 8];
        subkey_leading = (subkey_leading << 8) | subkey[byte_index];
        subkey_trailing = (subkey_trailing << 8) | subkey[byte_index + 8];
    }

    // Karatsuba: the middle product of the mixed halves stands in for the two cross products.
    mixed = leading ^ trailing;
    subkey_mixed = subkey_leading ^ subkey_trailing;
    words[0] = sz_ghash_carryless_multiply_serial_(trailing, subkey_trailing);
    words[1] = sz_ghash_carryless_multiply_high_serial_(trailing, subkey_trailing);
    words[2] = sz_ghash_carryless_multiply_serial_(leading, subkey_leading);
    words[3] = sz_ghash_carryless_multiply_high_serial_(leading, subkey_leading);
    middle_low = sz_ghash_carryless_multiply_serial_(mixed, subkey_mixed) ^ words[0] ^ words[2];
    middle_high = sz_ghash_carryless_multiply_high_serial_(mixed, subkey_mixed) ^ words[1] ^ words[3];
    words[1] ^= middle_low;
    words[2] ^= middle_high;

    words[3] = (words[3] << 1) | (words[2] >> 63);
    words[2] = (words[2] << 1) | (words[1] >> 63);
    words[1] = (words[1] << 1) | (words[0] >> 63);
    words[0] = words[0] << 1;
    words[2] ^= words[0] ^ (words[0] >> 1) ^ (words[0] >> 2) ^ (words[0] >> 7);
    words[1] ^= (words[0] << 63) ^ (words[0] << 62) ^ (words[0] << 57);
    words[3] ^= words[1] ^ (words[1] >> 1) ^ (words[1] >> 2) ^ (words[1] >> 7);
    words[2] ^= (words[1] << 63) ^ (words[1] << 62) ^ (words[1] << 57);

    for (byte_index = 0; byte_index != 8; ++byte_index) {
        accumulator[byte_index] = (sz_u8_t)(words[3] >> (56 - byte_index * 8));
        accumulator[byte_index + 8] = (sz_u8_t)(words[2] >> (56 - byte_index * 8));
    }
}

/** Absorbs one whole block into the running hash. */
STRINGZILLA_INLINE void sz_ghash_absorb_serial_(sz_u8_t *accumulator, sz_u8_t const *block, sz_u8_t const *subkey) {
    for (sz_size_t byte_index = 0; byte_index != 16; ++byte_index) accumulator[byte_index] ^= block[byte_index];
    sz_ghash_multiply_serial_(accumulator, subkey);
}

#pragma endregion Galois Hashing

#pragma region Streaming Interface

/** Whether @p length bytes after the @p text_length already transformed stay within the 2³⁶ − 32
 *  one nonce seals, as the tag's mask takes counter 1 and the message counts from 2. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_aes256_gcm_fits_(sz_u64_t text_length, sz_size_t length) {
    sz_u64_t const capacity = ((sz_u64_t)1 << 36) - 32;
    return (sz_bool_t)(text_length <= capacity && length <= capacity - text_length);
}

/** Ends a message by spending the length it had left, so that @c sz_aes256_gcm_fits_ admits neither
 *  another chunk nor another tag. */
STRINGZILLA_INLINE void sz_aes256_gcm_end_(sz_aes256_gcm_state_t *state) { state->text_length = ~(sz_u64_t)0; }

/**
 *  @brief Compares two authentication tags in time that does not depend on their contents.
 *  @return @c sz_true_k when all sixteen bytes match.
 *
 *  Accumulates every difference instead of returning at the first one, so an attacker cannot
 *  recover a forged tag byte by byte from how long the comparison ran.
 */
STRINGZILLA_INLINE sz_bool_t sz_aes256_tag_equal_serial_(sz_u8_t const volatile *first,
                                                         sz_u8_t const volatile *second) {
    volatile sz_u8_t difference = 0;
    sz_size_t byte_index;
    for (byte_index = 0; byte_index != STRINGZILLA_AES_BLOCK_LENGTH; ++byte_index)
        difference = (sz_u8_t)(difference | (first[byte_index] ^ second[byte_index]));
    return difference == 0 ? sz_true_k : sz_false_k;
}

/**
 *  @brief Fills the closing hash block with the associated-data and message
 *      bit lengths, big-endian.
 *  @param[out] lengths_vec Receives the sixteen bytes.
 *  @param[in] associated_length Bytes of associated data absorbed.
 *  @param[in] text_length Bytes of message absorbed.
 *
 *  Every backend closes its hash with this block, so it lives here rather than eight times over.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_lengths_serial_(sz_u128_vec_t *lengths_vec, sz_u64_t associated_length,
                                                      sz_u64_t text_length) {
    sz_u64_t const associated_bits = associated_length * 8, text_bits = text_length * 8;
#if STRINGZILLA_ARCH_BIG_ENDIAN_
    lengths_vec->u64s[0] = associated_bits;
    lengths_vec->u64s[1] = text_bits;
#else
    lengths_vec->u64s[0] = sz_u64_bytes_reverse(associated_bits);
    lengths_vec->u64s[1] = sz_u64_bytes_reverse(text_bits);
#endif
}

/**
 *  @brief Overwrites a finished state so the key schedule it embeds does not outlive the call.
 *
 *  Ordinary stores followed by one barrier, rather than writes through a @c volatile view:
 *  @c volatile forbids vectorization, so that form would cost 472 single-byte stores on
 *  every one-shot call.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_state_scrub_serial_(sz_aes256_gcm_state_t *state) {
    sz_u8_t *const bytes = (sz_u8_t *)state;
    sz_size_t byte_index;
    for (byte_index = 0; byte_index != sizeof(*state); ++byte_index) bytes[byte_index] = 0;
    sz_keep_alive_(state);
}

/** Keeps the tag verdict branch in its own symbol for constant-time checks. */
STRINGZILLA_OUTLINED sz_status_t sz_aes256_gcm_decrypt_finish_(sz_status_t verdict, sz_ptr_t target, sz_size_t length) {
    if (verdict != sz_success_k && length != 0) {
        memset(target, 0, length);
        sz_keep_alive_(target);
    }
    return verdict;
}

/** Prepares the payload both directions share: counter block, tag mask and empty carries. */
STRINGZILLA_INLINE void sz_aes256_gcm_begin_serial_(sz_aes256_gcm_state_t *state, sz_aes256_gcm_key_t const *key,
                                                    sz_u8_t const nonce[sz_at_least_(12)]) {
    sz_size_t byte_index;
    sz_u8_t initial[16];

    state->key = *key;
    for (byte_index = 0; byte_index != 16; ++byte_index)
        state->accumulator[byte_index] = 0, state->partial[byte_index] = 0, state->keystream[byte_index] = 0;

    // With a twelve-byte nonce the initial counter block is the nonce followed by a one, and the value
    // encrypted under it masks the finished hash. Data blocks start one past it.
    sz_aes256_counter_block_serial_(nonce, 1u, initial);
    sz_aes256_block_encrypt_serial_(&state->key.block, initial, state->tag_mask);
    for (byte_index = 0; byte_index != 16; ++byte_index) state->counter[byte_index] = initial[byte_index];

    state->associated_length = 0;
    state->text_length = 0;
    state->buffered = 0;
    state->keystream_used = STRINGZILLA_AES_BLOCK_LENGTH; // ? Forces the first message byte to derive a fresh block
}

/** Advances the big-endian counter occupying the last four bytes of the counter block. */
STRINGZILLA_INLINE void sz_aes256_counter_advance_serial_(sz_u8_t *counter) {
    for (sz_size_t byte_index = 16; byte_index-- != 12;)
        if (++counter[byte_index] != 0) break;
}

/** Absorbs associated data into the payload both directions share. */
STRINGZILLA_INLINE void sz_aes256_gcm_associate_serial_(sz_aes256_gcm_state_t *state, sz_cptr_t text,
                                                        sz_size_t length) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_size_t consumed = 0;

    // Associated data is hashed but never encrypted, so a partial block is completed in place.
    while (consumed != length) {
        sz_size_t const wanted_bytes = STRINGZILLA_AES_BLOCK_LENGTH - state->buffered;
        sz_size_t const taken_bytes = length - consumed < wanted_bytes ? length - consumed : wanted_bytes;
        for (sz_size_t byte_index = 0; byte_index != taken_bytes; ++byte_index)
            state->partial[state->buffered + byte_index] = input_bytes[consumed + byte_index];
        state->buffered = (sz_u8_t)(state->buffered + taken_bytes);
        consumed += taken_bytes;
        state->associated_length += taken_bytes;
        if (state->buffered == STRINGZILLA_AES_BLOCK_LENGTH) {
            sz_ghash_absorb_serial_(state->accumulator, state->partial, state->key.powers);
            state->buffered = 0;
        }
    }
}

/** Absorbs whatever @c partial holds, zero padded to a full block, and empties it. */
STRINGZILLA_INLINE void sz_aes256_gcm_flush_partial_serial_(sz_aes256_gcm_state_t *state) {
    if (state->buffered == 0) return;
    for (sz_size_t byte_index = state->buffered; byte_index != STRINGZILLA_AES_BLOCK_LENGTH; ++byte_index)
        state->partial[byte_index] = 0;
    sz_ghash_absorb_serial_(state->accumulator, state->partial, state->key.powers);
    state->buffered = 0;
}

/** Appends one ciphertext byte to the hash block, absorbing whenever it fills. */
STRINGZILLA_INLINE void sz_aes256_gcm_hash_byte_serial_(sz_aes256_gcm_state_t *state, sz_u8_t byte) {
    state->partial[state->buffered++] = byte;
    if (state->buffered == STRINGZILLA_AES_BLOCK_LENGTH) {
        sz_ghash_absorb_serial_(state->accumulator, state->partial, state->key.powers);
        state->buffered = 0;
    }
}

/**
 *  @brief Transforms a chunk and absorbs its ciphertext, whichever side of the call that is.
 *  @param[in,out] state The state.
 *  @param[in] text The chunk to transform.
 *  @param[in] length Bytes in the chunk.
 *  @param[out] output Receives the transformed bytes.
 *
 *  Two sixteen-byte rhythms run underneath a caller's arbitrary chunk sizes, and neither may
 *  restart at a chunk boundary.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_transform_serial_(sz_aes256_gcm_state_t *state, sz_cptr_t text, sz_size_t length,
                                                        sz_ptr_t output, sz_aes256_gcm_direction_t direction) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)output;
    sz_size_t produced = 0;
    sz_assert_no_overlap_(output, length, text, length);

    // Associated data ends the moment the first message byte arrives, and its tail needs padding.
    if (state->text_length == 0 && length != 0) sz_aes256_gcm_flush_partial_serial_(state);

    while (produced != length) {
        if (state->keystream_used == STRINGZILLA_AES_BLOCK_LENGTH) {
            sz_aes256_counter_advance_serial_(state->counter);
            sz_aes256_block_encrypt_serial_(&state->key.block, state->counter, state->keystream);
            state->keystream_used = 0;
        }
        {
            sz_u8_t const plaintext_byte = input_bytes[produced];
            sz_u8_t const transformed = (sz_u8_t)(plaintext_byte ^ state->keystream[state->keystream_used]);
            sz_u8_t const ciphertext_byte = direction == sz_aes256_gcm_decrypting_k ? plaintext_byte : transformed;
            output_bytes[produced] = transformed;
            sz_aes256_gcm_hash_byte_serial_(state, ciphertext_byte);
            ++state->keystream_used;
            ++state->text_length;
            ++produced;
        }
    }
}

/** Pads whatever is still pending, folds in the length block, and masks out the tag. */
STRINGZILLA_INLINE void sz_aes256_gcm_digest_serial_(sz_aes256_gcm_state_t const *state,
                                                     sz_u8_t tag[sz_at_least_(16)]) {
    sz_aes256_gcm_state_t finishing = *state;
    sz_u128_vec_t lengths_vec;
    sz_size_t byte_index;

    // Whatever is still pending gets padded here: an associated-data tail when the message was empty,
    // or the message's own trailing ciphertext bytes otherwise.
    sz_aes256_gcm_flush_partial_serial_(&finishing);

    sz_aes256_gcm_lengths_serial_(&lengths_vec, finishing.associated_length, finishing.text_length);
    sz_ghash_absorb_serial_(finishing.accumulator, lengths_vec.u8s, finishing.key.powers);

    for (byte_index = 0; byte_index != 16; ++byte_index)
        tag[byte_index] = (sz_u8_t)(finishing.accumulator[byte_index] ^ finishing.tag_mask[byte_index]);
}

STRINGZILLA_INLINE sz_status_t sz_aes256_gcm_decryptor_verify_serial_(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                      sz_u8_t const tag[sz_at_least_(16)]) {
    sz_u8_t expected[STRINGZILLA_AES_BLOCK_LENGTH];
    sz_aes256_gcm_digest_serial_(&decryptor->state, expected);
    return sz_aes256_tag_equal_serial_(expected, tag) == sz_true_k ? sz_success_k : sz_authentication_failed_k;
}

#pragma endregion Streaming Interface

#if STRINGZILLA_TARGET_SERIAL
#if STRINGZILLA_FAMILY_CIPHER

STRINGZILLA_API sz_status_t sz_aes256_key_init_serial(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)],
                                                      sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_key_init_serial_(key, secret);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_ctr_xor_serial(sz_aes256_key_t const *key, sz_u8_t const nonce[sz_at_least_(12)],
                                                     sz_u64_t byte_offset, sz_cptr_t text, sz_size_t length,
                                                     sz_ptr_t target, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_assert_no_overlap_(target, length, text, length);

    // Bytes past this nonce's last block continue under the next one, in a call of their own
    sz_u8_t carried_nonce[12];
    sz_size_t const reach = sz_aes256_ctr_carry_(nonce, byte_offset, length, carried_nonce);
    if (reach != length)
        sz_unused_(sz_aes256_ctr_xor_serial(key, nonce, byte_offset + reach, text + reach, length - reach,
                                            target + reach, stream));
    nonce = carried_nonce, length = reach;

    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)target;
    sz_u8_t counter[16], keystream[16];
    sz_size_t produced = 0;

    // The first block may start part way in, so its leading bytes are generated and discarded.
    sz_u32_t block_index = (sz_u32_t)(byte_offset / STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t within_block = (sz_size_t)(byte_offset % STRINGZILLA_AES_BLOCK_LENGTH);

    while (produced != length) {
        sz_aes256_counter_block_serial_(nonce, block_index, counter);
        sz_aes256_block_encrypt_serial_(key, counter, keystream);
        for (; within_block != STRINGZILLA_AES_BLOCK_LENGTH && produced != length; ++within_block, ++produced)
            output_bytes[produced] = (sz_u8_t)(input_bytes[produced] ^ keystream[within_block]);
        within_block = 0;
        ++block_index;
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_key_init_serial(sz_aes256_gcm_key_t *key,
                                                          sz_u8_t const secret[sz_at_least_(32)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u8_t zeros[16], subkey[16];
    sz_size_t byte_index, power_index;

    sz_aes256_key_init_serial_(&key->block, secret);
    for (byte_index = 0; byte_index != 16; ++byte_index) zeros[byte_index] = 0;
    sz_aes256_block_encrypt_serial_(&key->block, zeros, subkey);

    for (byte_index = 0; byte_index != 16; ++byte_index) key->powers[byte_index] = subkey[byte_index];
    for (power_index = 1; power_index != 8; ++power_index) {
        sz_u8_t *target = key->powers + power_index * 16;
        for (byte_index = 0; byte_index != 16; ++byte_index)
            target[byte_index] = key->powers[(power_index - 1) * 16 + byte_index];
        sz_ghash_multiply_serial_(target, subkey);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_init_serial(sz_aes256_gcm_encryptor_t *encryptor,
                                                                sz_aes256_gcm_key_t const *key,
                                                                sz_u8_t const nonce[sz_at_least_(12)],
                                                                sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_serial_(&encryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_associate_serial(sz_aes256_gcm_encryptor_t *encryptor,
                                                                     sz_cptr_t text, sz_size_t length,
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (encryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_serial_(&encryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_update_serial(sz_aes256_gcm_encryptor_t *encryptor, sz_cptr_t text,
                                                                  sz_size_t length, sz_ptr_t target,
                                                                  sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_serial_(&encryptor->state, text, length, target, sz_aes256_gcm_encrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_digest_serial(sz_aes256_gcm_encryptor_t *encryptor,
                                                                  sz_u8_t tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, 0)) return sz_overflow_risk_k;
    sz_aes256_gcm_digest_serial_(&encryptor->state, tag);
    sz_aes256_gcm_end_(&encryptor->state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_init_serial(sz_aes256_gcm_decryptor_t *decryptor,
                                                                sz_aes256_gcm_key_t const *key,
                                                                sz_u8_t const nonce[sz_at_least_(12)],
                                                                sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_serial_(&decryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_associate_serial(sz_aes256_gcm_decryptor_t *decryptor,
                                                                     sz_cptr_t text, sz_size_t length,
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (decryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_serial_(&decryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_update_unverified_serial(sz_aes256_gcm_decryptor_t *decryptor,
                                                                             sz_cptr_t text, sz_size_t length,
                                                                             sz_ptr_t target, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(decryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_serial_(&decryptor->state, text, length, target, sz_aes256_gcm_decrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_verify_serial(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                  sz_u8_t const tag[sz_at_least_(16)],
                                                                  sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_aes256_gcm_decryptor_verify_serial_(decryptor, tag);
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encrypt_serial(sz_aes256_gcm_key_t const *key,
                                                         sz_u8_t const nonce[sz_at_least_(12)], sz_cptr_t associated,
                                                         sz_size_t associated_length, sz_cptr_t text, sz_size_t length,
                                                         sz_ptr_t target, sz_u8_t tag[sz_at_least_(16)],
                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_encryptor_t encryptor;
    sz_aes256_gcm_begin_serial_(&encryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_serial_(&encryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_serial_(&encryptor.state, text, length, target, sz_aes256_gcm_encrypting_k);
    sz_aes256_gcm_digest_serial_(&encryptor.state, tag);
    sz_aes256_gcm_state_scrub_serial_(&encryptor.state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decrypt_serial(sz_aes256_gcm_key_t const *key,
                                                         sz_u8_t const nonce[sz_at_least_(12)], sz_cptr_t associated,
                                                         sz_size_t associated_length, sz_cptr_t text, sz_size_t length,
                                                         sz_ptr_t target, sz_u8_t const tag[sz_at_least_(16)],
                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_decryptor_t decryptor;
    sz_status_t verdict;
    sz_aes256_gcm_begin_serial_(&decryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_serial_(&decryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_serial_(&decryptor.state, text, length, target, sz_aes256_gcm_decrypting_k);
    verdict = sz_aes256_gcm_decryptor_verify_serial_(&decryptor, tag);
    sz_aes256_gcm_state_scrub_serial_(&decryptor.state);

    return sz_aes256_gcm_decrypt_finish_(verdict, target, length);
}
#endif // STRINGZILLA_FAMILY_CIPHER

#endif // STRINGZILLA_TARGET_SERIAL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_CIPHER_SERIAL_H_
