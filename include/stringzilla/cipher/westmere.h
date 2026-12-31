/**
 *  @file include/stringzilla/cipher/westmere.h
 *  @author Ash Vardanian
 *  @date August 4, 2026
 *  @brief Westmere (SSE4.2 + AES-NI + PCLMUL) backend for AES-256 encryption in counter
 *      and Galois/counter modes.
 *
 *  The fourteen rounds are written out rather than looped, for the reason
 *  <tt>cipher/icelake.h</tt> spells out.
 *
 *  @sa c/stringzilla/cipher.h
 */
#ifndef STRINGZILLA_CIPHER_WESTMERE_H_
#define STRINGZILLA_CIPHER_WESTMERE_H_

#include "stringzilla/types.h" // `sz_u8_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_WESTMERE_

#include "stringzilla/compare/westmere.h" // `sz_load_short_westmere_`
#include "stringzilla/cipher/serial.h"    // `sz_aes256_gcm_decrypting_k`, `sz_aes256_gcm_direction_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.2,aes,pclmul"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("sse4.2,aes,pclmul")
#endif

#pragma region Key Schedule

/**
 *  @brief Folds a substituted schedule word into the round key four words back, producing
 *      the next one.
 *  @param[in] previous_u8x16 The round key four words back, all four of its words in one register.
 *  @param[in] substituted_u8x16 The substituted word, already broadcast across every lane.
 *  @return The next round key.
 *
 *  FIPS 197 defines the schedule one word at a time, each word depending on the one before it.
 */
STRINGZILLA_INLINE __m128i sz_aes256_key_fold_westmere_(__m128i previous_u8x16, __m128i substituted_u8x16) {
    previous_u8x16 = _mm_xor_si128(previous_u8x16, _mm_slli_si128(previous_u8x16, 4));
    previous_u8x16 = _mm_xor_si128(previous_u8x16, _mm_slli_si128(previous_u8x16, 4));
    previous_u8x16 = _mm_xor_si128(previous_u8x16, _mm_slli_si128(previous_u8x16, 4));
    return _mm_xor_si128(previous_u8x16, substituted_u8x16);
}

STRINGZILLA_INLINE void sz_aes256_key_init_westmere_(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)]) {
    __m128i *schedule_u8x16 = (__m128i *)&key->round_keys[0];
    __m128i even_round_key_u8x16 = _mm_lddqu_si128((__m128i const *)secret);
    __m128i odd_round_key_u8x16 = _mm_lddqu_si128((__m128i const *)(secret + 16));

    // An AES-256 schedule alternates two steps: a rotated substitution against a round constant, which
    // the generation assist leaves in the top lane, and a plain substitution, which it leaves in the
    // third. Seven of the first and six of the second follow the two round keys the secret supplies.
    _mm_storeu_si128(schedule_u8x16 + 0, even_round_key_u8x16);
    _mm_storeu_si128(schedule_u8x16 + 1, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x01), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 2, even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        odd_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(even_round_key_u8x16, 0x00), 0xAA));
    _mm_storeu_si128(schedule_u8x16 + 3, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x02), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 4, even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        odd_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(even_round_key_u8x16, 0x00), 0xAA));
    _mm_storeu_si128(schedule_u8x16 + 5, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x04), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 6, even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        odd_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(even_round_key_u8x16, 0x00), 0xAA));
    _mm_storeu_si128(schedule_u8x16 + 7, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x08), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 8, even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        odd_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(even_round_key_u8x16, 0x00), 0xAA));
    _mm_storeu_si128(schedule_u8x16 + 9, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x10), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 10, even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        odd_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(even_round_key_u8x16, 0x00), 0xAA));
    _mm_storeu_si128(schedule_u8x16 + 11, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x20), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 12, even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        odd_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(even_round_key_u8x16, 0x00), 0xAA));
    _mm_storeu_si128(schedule_u8x16 + 13, odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_westmere_(
        even_round_key_u8x16, _mm_shuffle_epi32(_mm_aeskeygenassist_si128(odd_round_key_u8x16, 0x40), 0xFF));
    _mm_storeu_si128(schedule_u8x16 + 14, even_round_key_u8x16);
}

#pragma endregion Key Schedule

#pragma region Block Encryption

/**
 *  @brief Reads one round key out of an expanded schedule.
 *  @param[in] key The expanded schedule.
 *  @param[in] round_index Which of the fifteen round keys to read, zero through fourteen.
 *  @return The round key.
 */
STRINGZILLA_INLINE __m128i sz_aes256_round_key_westmere_(sz_aes256_key_t const *key, sz_size_t round_index) {
    return _mm_lddqu_si128((__m128i const *)&key->round_keys[round_index * 4]);
}

/**
 *  @brief Encrypts one block with the expanded schedule.
 *  @param[in] key The expanded schedule.
 *  @param[in] block_u8x16 The plaintext block.
 *  @return The ciphertext block.
 */
STRINGZILLA_INLINE __m128i sz_aes256_block_encrypt_westmere_(sz_aes256_key_t const *key, __m128i block_u8x16) {
    block_u8x16 = _mm_xor_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 0));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 1));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 2));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 3));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 4));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 5));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 6));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 7));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 8));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 9));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 10));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 11));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 12));
    block_u8x16 = _mm_aesenc_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 13));
    return _mm_aesenclast_si128(block_u8x16, sz_aes256_round_key_westmere_(key, 14));
}

/** Applies one middle round to all four chains, so the four issue back to back. */
STRINGZILLA_INLINE void sz_aes256_blocks_round_westmere_(sz_u512_vec_t *blocks_vec, __m128i round_key_u8x16) {
    blocks_vec->xmms[0] = _mm_aesenc_si128(blocks_vec->xmms[0], round_key_u8x16);
    blocks_vec->xmms[1] = _mm_aesenc_si128(blocks_vec->xmms[1], round_key_u8x16);
    blocks_vec->xmms[2] = _mm_aesenc_si128(blocks_vec->xmms[2], round_key_u8x16);
    blocks_vec->xmms[3] = _mm_aesenc_si128(blocks_vec->xmms[3], round_key_u8x16);
}

/**
 *  @brief Encrypts four blocks with the expanded schedule.
 *  @param[in] key The expanded schedule.
 *  @param[in] blocks_vec The four plaintext blocks.
 *  @return The four ciphertext blocks.
 *
 *  One round instruction has several cycles of latency and issues every cycle, so a single chain of
 *  fourteen dependent rounds leaves most of that throughput idle.
 */
STRINGZILLA_INLINE sz_u512_vec_t sz_aes256_blocks_encrypt_westmere_(sz_aes256_key_t const *key,
                                                                    sz_u512_vec_t blocks_vec) {
    __m128i round_key_u8x16 = sz_aes256_round_key_westmere_(key, 0);

    blocks_vec.xmms[0] = _mm_xor_si128(blocks_vec.xmms[0], round_key_u8x16);
    blocks_vec.xmms[1] = _mm_xor_si128(blocks_vec.xmms[1], round_key_u8x16);
    blocks_vec.xmms[2] = _mm_xor_si128(blocks_vec.xmms[2], round_key_u8x16);
    blocks_vec.xmms[3] = _mm_xor_si128(blocks_vec.xmms[3], round_key_u8x16);
    // The thirteen middle rounds are written out rather than looped, because a loop leaves the
    // unrolling to the optimizer and the optimizer only does it at `-O3`.
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 1));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 2));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 3));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 4));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 5));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 6));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 7));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 8));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 9));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 10));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 11));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 12));
    sz_aes256_blocks_round_westmere_(&blocks_vec, sz_aes256_round_key_westmere_(key, 13));
    round_key_u8x16 = sz_aes256_round_key_westmere_(key, 14);
    blocks_vec.xmms[0] = _mm_aesenclast_si128(blocks_vec.xmms[0], round_key_u8x16);
    blocks_vec.xmms[1] = _mm_aesenclast_si128(blocks_vec.xmms[1], round_key_u8x16);
    blocks_vec.xmms[2] = _mm_aesenclast_si128(blocks_vec.xmms[2], round_key_u8x16);
    blocks_vec.xmms[3] = _mm_aesenclast_si128(blocks_vec.xmms[3], round_key_u8x16);
    return blocks_vec;
}

#pragma endregion Block Encryption

#pragma region Counter Mode

/**
 *  @brief Places the twelve nonce bytes in a counter block whose trailing index word is zero.
 *  @param[in] nonce The twelve nonce bytes.
 *  @return The counter block for index zero.
 */
STRINGZILLA_INLINE __m128i sz_aes256_counter_base_westmere_(sz_u8_t const *nonce) {
    // Only twelve bytes are readable and SSE has no masked load, so this reads eight then four.
    __m128i const leading_u8x16 = _mm_loadl_epi64((__m128i const *)nonce);
    __m128i const trailing_u8x16 = _mm_loadu_si32(nonce + 8);
    return _mm_unpacklo_epi64(leading_u8x16, trailing_u8x16);
}

/**
 *  @brief Completes a counter block with a big-endian block index in its trailing word.
 *  @param[in] counter_base_u8x16 A counter block carrying the nonce, whose trailing
 *      word is overwritten.
 *  @param[in] block_index The block index.
 *  @return The counter block for that index.
 */
STRINGZILLA_INLINE __m128i sz_aes256_counter_block_westmere_(__m128i counter_base_u8x16, sz_u32_t block_index) {
    return _mm_insert_epi32(counter_base_u8x16, (int)sz_u32_bytes_reverse(block_index), 3);
}

#pragma endregion Counter Mode

#pragma region Galois Hashing

/** The byte order that moves a hash block between the tag's byte order and the multiplier's. */
STRINGZILLA_INLINE sz_u8_t const *sz_ghash_byte_order_westmere_(void) {
    static sz_align_(64) sz_u8_t const order[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    return &order[0];
}

/**
 *  @brief Reverses a hash block between the tag's byte order and the multiplier's.
 *  @param[in] block_u8x16 The block in either order.
 *  @return The same block in the other order.
 *
 *  The tag is defined over blocks whose leading bit is the field element's lowest coefficient,
 *  which is the opposite of how a carry-less multiply reads its operands.
 */
STRINGZILLA_INLINE __m128i sz_ghash_reflect_westmere_(__m128i block_u8x16) {
    return _mm_shuffle_epi8(block_u8x16, _mm_load_si128((__m128i const *)sz_ghash_byte_order_westmere_()));
}

/**
 *  @brief Loads a hash block from the tag's byte order into the multiplier's.
 *  @param[in] block The sixteen block bytes.
 *  @return The reflected block.
 */
STRINGZILLA_INLINE __m128i sz_ghash_load_westmere_(sz_u8_t const *block) {
    return sz_ghash_reflect_westmere_(_mm_lddqu_si128((__m128i const *)block));
}

/** Compares two tags in constant time; @c sz_true_k when all sixteen bytes match. */
STRINGZILLA_INLINE sz_bool_t sz_aes256_tag_equal_westmere_(sz_u8_t const *first, sz_u8_t const *second) {
    __m128i const first_u8x16 = _mm_lddqu_si128((__m128i const *)first);
    __m128i const second_u8x16 = _mm_lddqu_si128((__m128i const *)second);
    int const matching = _mm_movemask_epi8(_mm_cmpeq_epi8(first_u8x16, second_u8x16));
    return matching == 0xFFFF ? sz_true_k : sz_false_k;
}

/**
 *  @brief Loads a pending block with everything past @p buffered forced to zero.
 *
 *  A lane-identity compare rather than a byte loop, which GCC lowered to a LibC fill call and clang
 *  to branchy scalar stores, both then stalling on store forwarding.
 */
STRINGZILLA_INLINE __m128i sz_ghash_load_padded_westmere_(sz_u8_t const *block, sz_size_t buffered) {
    __m128i const lane_ids_u8x16 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i const keep_u8x16 = _mm_cmpgt_epi8(_mm_set1_epi8((char)buffered), lane_ids_u8x16);
    __m128i const loaded_u8x16 = _mm_lddqu_si128((__m128i const *)block);
    return sz_ghash_reflect_westmere_(_mm_and_si128(loaded_u8x16, keep_u8x16));
}

/**
 *  @brief Stores a hash block back in the tag's byte order.
 *  @param[in] value_u8x16 The reflected block.
 *  @param[out] block Receives the sixteen bytes.
 */
STRINGZILLA_INLINE void sz_ghash_store_westmere_(__m128i value_u8x16, sz_u8_t *block) {
    _mm_storeu_si128((__m128i *)block, sz_ghash_reflect_westmere_(value_u8x16));
}

/**
 *  @brief Accumulates the 256-bit carry-less product of two reflected blocks into a running triple.
 *  @param[in] multiplicand_u8x16 One reflected operand.
 *  @param[in] multiplier_u8x16 The other reflected operand.
 *  @param[in,out] low_u8x16 Accumulates the product of the two low halves.
 *  @param[in,out] middle_u8x16 Accumulates both cross products.
 *  @param[in,out] high_u8x16 Accumulates the product of the two high halves.
 *
 *  Splitting the schoolbook product from its reduction is what lets several blocks share one
 *  reduction: the field is linear, so the partial products of a whole group may be summed
 *  before folding once.
 */
STRINGZILLA_INLINE void sz_ghash_accumulate_westmere_(__m128i multiplicand_u8x16, __m128i multiplier_u8x16,
                                                      __m128i *low_u8x16, __m128i *middle_u8x16, __m128i *high_u8x16) {
    *low_u8x16 = _mm_xor_si128(*low_u8x16, _mm_clmulepi64_si128(multiplicand_u8x16, multiplier_u8x16, 0x00));
    *middle_u8x16 = _mm_xor_si128(*middle_u8x16, _mm_clmulepi64_si128(multiplicand_u8x16, multiplier_u8x16, 0x10));
    *middle_u8x16 = _mm_xor_si128(*middle_u8x16, _mm_clmulepi64_si128(multiplicand_u8x16, multiplier_u8x16, 0x01));
    *high_u8x16 = _mm_xor_si128(*high_u8x16, _mm_clmulepi64_si128(multiplicand_u8x16, multiplier_u8x16, 0x11));
}

/**
 *  @brief Folds an accumulated triple into one reflected block.
 *  @param[in] product_low_u8x16 The accumulated low halves.
 *  @param[in] product_middle_u8x16 The accumulated cross products.
 *  @param[in] product_high_u8x16 The accumulated high halves.
 *  @return The reduced product, reflected.
 *
 *  The cross products straddle the halves, so they are split and merged first.
 */
STRINGZILLA_INLINE __m128i sz_ghash_reduce_westmere_(__m128i product_low_u8x16, __m128i product_middle_u8x16,
                                                     __m128i product_high_u8x16) {
    __m128i low_carries_u8x16, high_carries_u8x16, crossing_carry_u8x16, folded_u8x16, folded_spill_bits_u8x16,
        reduced_taps_u8x16;

    product_low_u8x16 = _mm_xor_si128(product_low_u8x16, _mm_slli_si128(product_middle_u8x16, 8));
    product_high_u8x16 = _mm_xor_si128(product_high_u8x16, _mm_srli_si128(product_middle_u8x16, 8));

    low_carries_u8x16 = _mm_srli_epi32(product_low_u8x16, 31);
    high_carries_u8x16 = _mm_srli_epi32(product_high_u8x16, 31);
    crossing_carry_u8x16 = _mm_srli_si128(low_carries_u8x16, 12);
    product_low_u8x16 = _mm_or_si128(_mm_slli_epi32(product_low_u8x16, 1), _mm_slli_si128(low_carries_u8x16, 4));
    product_high_u8x16 = _mm_or_si128(_mm_slli_epi32(product_high_u8x16, 1), _mm_slli_si128(high_carries_u8x16, 4));
    product_high_u8x16 = _mm_or_si128(product_high_u8x16, crossing_carry_u8x16);

    folded_u8x16 = _mm_slli_epi32(product_low_u8x16, 31);
    folded_u8x16 = _mm_xor_si128(folded_u8x16, _mm_slli_epi32(product_low_u8x16, 30));
    folded_u8x16 = _mm_xor_si128(folded_u8x16, _mm_slli_epi32(product_low_u8x16, 25));
    folded_spill_bits_u8x16 = _mm_srli_si128(folded_u8x16, 4);
    product_low_u8x16 = _mm_xor_si128(product_low_u8x16, _mm_slli_si128(folded_u8x16, 12));

    reduced_taps_u8x16 = _mm_srli_epi32(product_low_u8x16, 1);
    reduced_taps_u8x16 = _mm_xor_si128(reduced_taps_u8x16, _mm_srli_epi32(product_low_u8x16, 2));
    reduced_taps_u8x16 = _mm_xor_si128(reduced_taps_u8x16, _mm_srli_epi32(product_low_u8x16, 7));
    reduced_taps_u8x16 = _mm_xor_si128(reduced_taps_u8x16, folded_spill_bits_u8x16);
    return _mm_xor_si128(product_high_u8x16, _mm_xor_si128(product_low_u8x16, reduced_taps_u8x16));
}

/**
 *  @brief Multiplies two reflected blocks in the Galois field the tag is built over.
 *  @param[in] accumulator_u8x16 The running hash, reflected.
 *  @param[in] subkey_u8x16 One of the reflected subkey powers.
 *  @return The reduced product, reflected.
 */
STRINGZILLA_INLINE __m128i sz_ghash_multiply_westmere_(__m128i accumulator_u8x16, __m128i subkey_u8x16) {
    __m128i product_low_u8x16 = _mm_setzero_si128(), product_middle_u8x16 = _mm_setzero_si128(),
            product_high_u8x16 = _mm_setzero_si128();
    sz_ghash_accumulate_westmere_(accumulator_u8x16, subkey_u8x16, &product_low_u8x16, &product_middle_u8x16,
                                  &product_high_u8x16);
    return sz_ghash_reduce_westmere_(product_low_u8x16, product_middle_u8x16, product_high_u8x16);
}

/**
 *  @brief Absorbs one reflected block into the running hash.
 *  @param[in] accumulator_u8x16 The running hash, reflected.
 *  @param[in] block_u8x16 The reflected block to absorb.
 *  @param[in] subkey_u8x16 The reflected hash subkey.
 *  @return The updated running hash, reflected.
 */
STRINGZILLA_INLINE __m128i sz_ghash_absorb_westmere_(__m128i accumulator_u8x16, __m128i block_u8x16,
                                                     __m128i subkey_u8x16) {
    return sz_ghash_multiply_westmere_(_mm_xor_si128(accumulator_u8x16, block_u8x16), subkey_u8x16);
}

/**
 *  @brief Loads the first four subkey powers, descending, so power @c j pairs with block @c j
 *      of a group.
 *  @param[in] powers The eight subkey powers in the tag's byte order, ascending.
 *  @return The reflected powers H⁴, H³, H², H¹.
 */
STRINGZILLA_INLINE sz_u512_vec_t sz_ghash_descending_powers_westmere_(sz_u8_t const *powers) {
    sz_u512_vec_t powers_vec;
    powers_vec.xmms[0] = sz_ghash_load_westmere_(powers + 3 * STRINGZILLA_AES_BLOCK_LENGTH);
    powers_vec.xmms[1] = sz_ghash_load_westmere_(powers + 2 * STRINGZILLA_AES_BLOCK_LENGTH);
    powers_vec.xmms[2] = sz_ghash_load_westmere_(powers + 1 * STRINGZILLA_AES_BLOCK_LENGTH);
    powers_vec.xmms[3] = sz_ghash_load_westmere_(powers + 0 * STRINGZILLA_AES_BLOCK_LENGTH);
    return powers_vec;
}

/**
 *  @brief Absorbs four reflected blocks into the running hash with a single field reduction.
 *  @param[in] accumulator_u8x16 The running hash, reflected.
 *  @param[in] blocks_vec The four reflected blocks, in the order they arrived.
 *  @param[in] powers_vec The reflected powers H⁴ through H¹.
 *  @return The updated running hash, reflected.
 *
 *  Four absorbed blocks expand to (Y ⊕ X₁) H⁴ ⊕ X₂ H³ ⊕ X₃ H² ⊕ X₄ H, which needs four
 *  multiplies either way but only one reduction instead of four.
 */
STRINGZILLA_INLINE __m128i sz_ghash_absorb_four_westmere_(__m128i accumulator_u8x16, sz_u512_vec_t blocks_vec,
                                                          sz_u512_vec_t powers_vec) {
    __m128i product_low_u8x16 = _mm_setzero_si128(), product_middle_u8x16 = _mm_setzero_si128(),
            product_high_u8x16 = _mm_setzero_si128();
    sz_ghash_accumulate_westmere_(_mm_xor_si128(accumulator_u8x16, blocks_vec.xmms[0]), powers_vec.xmms[0],
                                  &product_low_u8x16, &product_middle_u8x16, &product_high_u8x16);
    sz_ghash_accumulate_westmere_(blocks_vec.xmms[1], powers_vec.xmms[1], &product_low_u8x16, &product_middle_u8x16,
                                  &product_high_u8x16);
    sz_ghash_accumulate_westmere_(blocks_vec.xmms[2], powers_vec.xmms[2], &product_low_u8x16, &product_middle_u8x16,
                                  &product_high_u8x16);
    sz_ghash_accumulate_westmere_(blocks_vec.xmms[3], powers_vec.xmms[3], &product_low_u8x16, &product_middle_u8x16,
                                  &product_high_u8x16);
    return sz_ghash_reduce_westmere_(product_low_u8x16, product_middle_u8x16, product_high_u8x16);
}

#pragma endregion Galois Hashing

#pragma region Streaming Interface

/**
 *  @brief Overwrites a finished state so the key schedule it embeds does not outlive the call.
 *
 *  The size is known at compile time, so both bounds are constants and the fill unrolls into
 *  twenty-nine whole-register stores and an eight-byte tail.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_state_scrub_westmere_(sz_aes256_gcm_state_t *state) {
    sz_u8_t *const bytes = (sz_u8_t *)state;
    __m128i const zeros_u8x16 = _mm_setzero_si128();
    sz_size_t byte_index = 0;
    for (; byte_index + 16 <= sizeof(*state); byte_index += 16)
        _mm_storeu_si128((__m128i *)(bytes + byte_index), zeros_u8x16);
    for (; byte_index != sizeof(*state); ++byte_index) bytes[byte_index] = 0;
    sz_keep_alive_(state);
}

/** Prepares the payload both directions share: counter block, tag mask and empty carries. */
STRINGZILLA_INLINE void sz_aes256_gcm_begin_westmere_(sz_aes256_gcm_state_t *state, sz_aes256_gcm_key_t const *key,
                                                      sz_u8_t const nonce[sz_at_least_(12)]) {
    __m128i initial_u8x16;

    state->key = *key;

    // With a twelve-byte nonce the initial counter block is the nonce followed by a one, and the value
    // encrypted under it masks the finished hash. Data blocks start one past it.
    initial_u8x16 = sz_aes256_counter_block_westmere_(sz_aes256_counter_base_westmere_(nonce), 1u);
    _mm_storeu_si128((__m128i *)state->tag_mask, sz_aes256_block_encrypt_westmere_(&state->key.block, initial_u8x16));
    _mm_storeu_si128((__m128i *)state->counter, initial_u8x16);
    _mm_storeu_si128((__m128i *)state->accumulator, _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)state->partial, _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)state->keystream, _mm_setzero_si128());

    state->associated_length = 0;
    state->text_length = 0;
    state->buffered = 0;
    state->keystream_used = STRINGZILLA_AES_BLOCK_LENGTH; // ? Forces the first message byte to derive a fresh block
}

/** Absorbs associated data into the payload both directions share. */
STRINGZILLA_INLINE void sz_aes256_gcm_associate_westmere_(sz_aes256_gcm_state_t *state, sz_cptr_t text,
                                                          sz_size_t length) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    __m128i const subkey_u8x16 = sz_ghash_load_westmere_(state->key.powers);
    sz_u512_vec_t const powers_vec = sz_ghash_descending_powers_westmere_(state->key.powers);
    __m128i accumulator_u8x16;
    sz_size_t consumed = 0, byte_index;

    if (length == 0) return;
    accumulator_u8x16 = sz_ghash_load_westmere_(state->accumulator);
    state->associated_length += length;

    // Associated data is hashed but never encrypted, so a partial block is completed in place.
    if (state->buffered != 0) {
        sz_size_t const available_bytes = STRINGZILLA_AES_BLOCK_LENGTH - state->buffered;
        sz_size_t const taken_bytes = length < available_bytes ? length : available_bytes;
        for (byte_index = 0; byte_index != taken_bytes; ++byte_index)
            state->partial[state->buffered + byte_index] = input_bytes[byte_index];
        state->buffered = (sz_u8_t)(state->buffered + taken_bytes);
        consumed = taken_bytes;
        if (state->buffered == STRINGZILLA_AES_BLOCK_LENGTH) {
            accumulator_u8x16 = sz_ghash_absorb_westmere_(accumulator_u8x16, sz_ghash_load_westmere_(state->partial),
                                                          subkey_u8x16);
            state->buffered = 0;
        }
    }

    for (; consumed + 4 * STRINGZILLA_AES_BLOCK_LENGTH <= length; consumed += 4 * STRINGZILLA_AES_BLOCK_LENGTH) {
        sz_u512_vec_t blocks_vec;
        blocks_vec.xmms[0] = sz_ghash_load_westmere_(input_bytes + consumed + 0 * STRINGZILLA_AES_BLOCK_LENGTH);
        blocks_vec.xmms[1] = sz_ghash_load_westmere_(input_bytes + consumed + 1 * STRINGZILLA_AES_BLOCK_LENGTH);
        blocks_vec.xmms[2] = sz_ghash_load_westmere_(input_bytes + consumed + 2 * STRINGZILLA_AES_BLOCK_LENGTH);
        blocks_vec.xmms[3] = sz_ghash_load_westmere_(input_bytes + consumed + 3 * STRINGZILLA_AES_BLOCK_LENGTH);
        accumulator_u8x16 = sz_ghash_absorb_four_westmere_(accumulator_u8x16, blocks_vec, powers_vec);
    }
    for (; consumed + STRINGZILLA_AES_BLOCK_LENGTH <= length; consumed += STRINGZILLA_AES_BLOCK_LENGTH)
        accumulator_u8x16 = sz_ghash_absorb_westmere_(accumulator_u8x16,
                                                      sz_ghash_load_westmere_(input_bytes + consumed), subkey_u8x16);
    if (consumed != length) {
        // One lane, as hashing reads it whole and would stall on byte stores
        _mm_storeu_si128((__m128i *)state->partial,
                         sz_load_short_westmere_((sz_cptr_t)input_bytes + consumed, length - consumed));
        state->buffered = (sz_u8_t)(length - consumed);
    }

    sz_ghash_store_westmere_(accumulator_u8x16, state->accumulator);
}

/**
 *  @brief Spends what is left of the keystream block the state carries, one byte at a time.
 *  @param[in,out] state The state, whose two sixteen-byte counters advance together here.
 *  @param[in] input The bytes to transform.
 *  @param[out] output Receives the transformed bytes.
 *  @param[in] count Bytes to consume, never more than the keystream block has left.
 *  @param[in] accumulator_u8x16 The running hash, reflected.
 *  @param[in] subkey_u8x16 The reflected hash subkey.
 *  @param[in] direction Which buffer the hash absorbs.
 *  @return The updated running hash, reflected.
 *
 *  Through the message the keystream offset and the hash offset are the same number, because
 *  every byte spends one of each, so a chunk that ends mid block leaves both mid block and
 *  this resumes both.
 */
STRINGZILLA_INLINE __m128i sz_aes256_gcm_spend_westmere_(sz_aes256_gcm_state_t *state, sz_u8_t const *input,
                                                         sz_u8_t *output, sz_size_t count, __m128i accumulator_u8x16,
                                                         __m128i subkey_u8x16, sz_aes256_gcm_direction_t direction) {
    sz_size_t const resumed_offset = state->keystream_used;
    sz_size_t byte_index;

    // Scalar: SSE has no masked load or store, so a partial run cannot move without a
    // round trip through memory. Ice Lake, SVE2, RVV and Power do it a run at a time.
    for (byte_index = 0; byte_index != count; ++byte_index) {
        sz_u8_t const plaintext_byte = input[byte_index];
        sz_u8_t const transformed = (sz_u8_t)(plaintext_byte ^ state->keystream[resumed_offset + byte_index]);
        output[byte_index] = transformed;
        state->partial[resumed_offset + byte_index] = direction == sz_aes256_gcm_decrypting_k ? plaintext_byte
                                                                                              : transformed;
    }
    state->keystream_used = state->buffered = (sz_u8_t)(resumed_offset + count);
    if (state->buffered == STRINGZILLA_AES_BLOCK_LENGTH) {
        accumulator_u8x16 = sz_ghash_absorb_westmere_(accumulator_u8x16, sz_ghash_load_westmere_(state->partial),
                                                      subkey_u8x16);
        state->buffered = 0;
    }
    return accumulator_u8x16;
}

/**
 *  @brief Transforms a chunk and absorbs its ciphertext, whichever side of the call that is.
 *  @param[in,out] state The state.
 *  @param[in] text The chunk to transform.
 *  @param[in] length Bytes in the chunk.
 *  @param[out] output Receives the transformed bytes.
 *  @param[in] direction Which buffer the hash absorbs.
 *
 *  Three passes, because two sixteen-byte rhythms run underneath a caller's arbitrary chunk sizes
 *  and neither may restart at a chunk boundary: whatever the previous chunk left of its keystream
 *  block, then whole blocks four at a time, then a trailing block that the next chunk will resume.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_transform_westmere_(sz_aes256_gcm_state_t *state, sz_cptr_t text,
                                                          sz_size_t length, sz_ptr_t output,
                                                          sz_aes256_gcm_direction_t direction) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)output;
    __m128i const subkey_u8x16 = sz_ghash_load_westmere_(state->key.powers);
    __m128i const cipher_mask_u8x16 = direction == sz_aes256_gcm_decrypting_k ? _mm_set1_epi8(-1) : _mm_setzero_si128();
    sz_u512_vec_t const powers_vec = sz_ghash_descending_powers_westmere_(state->key.powers);
    sz_u128_vec_t counter_vec;
    __m128i accumulator_u8x16;
    sz_u32_t block_index;
    sz_size_t produced = 0, lane_index;
    sz_assert_no_overlap_(output, length, text, length);

    if (length == 0) return;
    accumulator_u8x16 = sz_ghash_load_westmere_(state->accumulator);

    // Associated data ends the moment the first message byte arrives, and its tail needs padding.
    if (state->text_length == 0 && state->buffered != 0) {
        accumulator_u8x16 = sz_ghash_absorb_westmere_(
            accumulator_u8x16, sz_ghash_load_padded_westmere_(state->partial, state->buffered), subkey_u8x16);
        state->buffered = 0;
    }

    counter_vec.xmm = _mm_lddqu_si128((__m128i const *)state->counter);
    block_index = sz_u32_bytes_reverse(counter_vec.u32s[3]);

    if (state->keystream_used != STRINGZILLA_AES_BLOCK_LENGTH) {
        sz_size_t const available_bytes = STRINGZILLA_AES_BLOCK_LENGTH - state->keystream_used;
        sz_size_t const taken_bytes = length < available_bytes ? length : available_bytes;
        accumulator_u8x16 = sz_aes256_gcm_spend_westmere_(state, input_bytes, output_bytes, taken_bytes,
                                                          accumulator_u8x16, subkey_u8x16, direction);
        produced = taken_bytes;
    }

    for (; produced + 4 * STRINGZILLA_AES_BLOCK_LENGTH <= length; produced += 4 * STRINGZILLA_AES_BLOCK_LENGTH) {
        sz_u512_vec_t keystream_vec, ciphertext_vec;
        keystream_vec.xmms[0] = sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index + 1);
        keystream_vec.xmms[1] = sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index + 2);
        keystream_vec.xmms[2] = sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index + 3);
        keystream_vec.xmms[3] = sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index + 4);
        block_index += 4;
        keystream_vec = sz_aes256_blocks_encrypt_westmere_(&state->key.block, keystream_vec);
        for (lane_index = 0; lane_index != 4; ++lane_index) {
            sz_size_t const lane_offset = produced + lane_index * STRINGZILLA_AES_BLOCK_LENGTH;
            __m128i const original_u8x16 = _mm_lddqu_si128((__m128i const *)(input_bytes + lane_offset));
            __m128i const transformed_u8x16 = _mm_xor_si128(original_u8x16, keystream_vec.xmms[lane_index]);
            __m128i const ciphertext_u8x16 = _mm_blendv_epi8(transformed_u8x16, original_u8x16, cipher_mask_u8x16);
            ciphertext_vec.xmms[lane_index] = sz_ghash_reflect_westmere_(ciphertext_u8x16);
            _mm_storeu_si128((__m128i *)(output_bytes + lane_offset), transformed_u8x16);
        }
        accumulator_u8x16 = sz_ghash_absorb_four_westmere_(accumulator_u8x16, ciphertext_vec, powers_vec);
    }

    for (; produced + STRINGZILLA_AES_BLOCK_LENGTH <= length; produced += STRINGZILLA_AES_BLOCK_LENGTH) {
        __m128i const original_u8x16 = _mm_lddqu_si128((__m128i const *)(input_bytes + produced));
        __m128i counter_u8x16, keystream_u8x16, transformed_u8x16, ciphertext_u8x16;
        block_index += 1;
        counter_u8x16 = sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index);
        keystream_u8x16 = sz_aes256_block_encrypt_westmere_(&state->key.block, counter_u8x16);
        transformed_u8x16 = _mm_xor_si128(original_u8x16, keystream_u8x16);
        ciphertext_u8x16 = _mm_blendv_epi8(transformed_u8x16, original_u8x16, cipher_mask_u8x16);
        _mm_storeu_si128((__m128i *)(output_bytes + produced), transformed_u8x16);
        accumulator_u8x16 = sz_ghash_absorb_westmere_(accumulator_u8x16, sz_ghash_reflect_westmere_(ciphertext_u8x16),
                                                      subkey_u8x16);
    }

    if (produced != length) {
        sz_size_t const tail_length = length - produced;
        __m128i const original_u8x16 = sz_load_short_westmere_((sz_cptr_t)input_bytes + produced, tail_length);
        __m128i counter_u8x16, keystream_u8x16;
        sz_u128_vec_t transformed_vec;
        block_index += 1;
        counter_u8x16 = sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index);
        keystream_u8x16 = sz_aes256_block_encrypt_westmere_(&state->key.block, counter_u8x16);
        transformed_vec.xmm = _mm_xor_si128(original_u8x16, keystream_u8x16);
        for (sz_size_t byte_index = 0; byte_index != tail_length; ++byte_index)
            output_bytes[produced + byte_index] = transformed_vec.u8s[byte_index];
        // One lane, as byte stores would stall the hash, which masks off the bytes past the tail
        _mm_storeu_si128((__m128i *)state->partial,
                         _mm_blendv_epi8(transformed_vec.xmm, original_u8x16, cipher_mask_u8x16));
        _mm_storeu_si128((__m128i *)state->keystream, keystream_u8x16);
        state->keystream_used = state->buffered = (sz_u8_t)tail_length;
    }

    state->text_length += length;
    sz_ghash_store_westmere_(accumulator_u8x16, state->accumulator);
    _mm_storeu_si128((__m128i *)state->counter, sz_aes256_counter_block_westmere_(counter_vec.xmm, block_index));
}

/** Folds the pending block and the length block into the hash, then unmasks it into the tag. */
STRINGZILLA_INLINE void sz_aes256_gcm_digest_westmere_(sz_aes256_gcm_state_t const *state,
                                                       sz_u8_t tag[sz_at_least_(16)]) {
    __m128i const subkey_u8x16 = sz_ghash_load_westmere_(state->key.powers);
    __m128i accumulator_u8x16 = sz_ghash_load_westmere_(state->accumulator);
    sz_u128_vec_t lengths_vec;

    // Whatever is still pending gets padded here: an associated-data tail when the message was empty,
    // or the message's own trailing ciphertext bytes otherwise.
    if (state->buffered != 0) {
        accumulator_u8x16 = sz_ghash_absorb_westmere_(
            accumulator_u8x16, sz_ghash_load_padded_westmere_(state->partial, state->buffered), subkey_u8x16);
    }

    sz_aes256_gcm_lengths_serial_(&lengths_vec, state->associated_length, state->text_length);
    accumulator_u8x16 = sz_ghash_absorb_westmere_(accumulator_u8x16, sz_ghash_reflect_westmere_(lengths_vec.xmm),
                                                  subkey_u8x16);

    _mm_storeu_si128((__m128i *)tag, _mm_xor_si128(sz_ghash_reflect_westmere_(accumulator_u8x16),
                                                   _mm_lddqu_si128((__m128i const *)state->tag_mask)));
}

STRINGZILLA_INLINE sz_status_t sz_aes256_gcm_decryptor_verify_westmere_(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                        sz_u8_t const tag[sz_at_least_(16)]) {
    sz_u128_vec_t expected_vec;
    sz_aes256_gcm_digest_westmere_(&decryptor->state, expected_vec.u8s);
    return sz_aes256_tag_equal_westmere_(expected_vec.u8s, tag) == sz_true_k ? sz_success_k
                                                                             : sz_authentication_failed_k;
}

#pragma endregion Streaming Interface

#if STRINGZILLA_TARGET_WESTMERE
#if STRINGZILLA_FAMILY_CIPHER

STRINGZILLA_API sz_status_t sz_aes256_key_init_westmere(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)],
                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_key_init_westmere_(key, secret);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_ctr_xor_westmere(sz_aes256_key_t const *key,
                                                       sz_u8_t const nonce[sz_at_least_(12)], sz_u64_t byte_offset,
                                                       sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_assert_no_overlap_(target, length, text, length);

    // Bytes past this nonce's last block continue under the next one, in a call of their own
    sz_u8_t carried_nonce[12];
    sz_size_t const reach = sz_aes256_ctr_carry_(nonce, byte_offset, length, carried_nonce);
    if (reach != length)
        sz_unused_(sz_aes256_ctr_xor_westmere(key, nonce, byte_offset + reach, text + reach, length - reach,
                                              target + reach, stream));
    nonce = carried_nonce, length = reach;

    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)target;
    __m128i const counter_base_u8x16 = sz_aes256_counter_base_westmere_(nonce);
    sz_u32_t block_index = (sz_u32_t)(byte_offset / STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t within_block = (sz_size_t)(byte_offset % STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t produced = 0, lane_index;

    // An unaligned start generates its first block whole and discards the leading bytes.
    if (within_block != 0 && length != 0) {
        __m128i const counter_u8x16 = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index);
        sz_u128_vec_t keystream_vec;
        keystream_vec.xmm = sz_aes256_block_encrypt_westmere_(key, counter_u8x16);
        // Stays a byte loop: SSE has no masked store, and writing the register would touch bytes
        // the caller did not hand us. Ice Lake and SVE2 do this run with predication.
        for (; within_block != STRINGZILLA_AES_BLOCK_LENGTH && produced != length; ++within_block, ++produced)
            output_bytes[produced] = (sz_u8_t)(input_bytes[produced] ^ keystream_vec.u8s[within_block]);
        ++block_index;
    }

    for (; produced + 4 * STRINGZILLA_AES_BLOCK_LENGTH <= length; produced += 4 * STRINGZILLA_AES_BLOCK_LENGTH) {
        sz_u512_vec_t keystream_vec;
        keystream_vec.xmms[0] = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index + 0);
        keystream_vec.xmms[1] = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index + 1);
        keystream_vec.xmms[2] = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index + 2);
        keystream_vec.xmms[3] = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index + 3);
        block_index += 4;
        keystream_vec = sz_aes256_blocks_encrypt_westmere_(key, keystream_vec);
        for (lane_index = 0; lane_index != 4; ++lane_index) {
            sz_size_t const lane_offset = produced + lane_index * STRINGZILLA_AES_BLOCK_LENGTH;
            __m128i const original_u8x16 = _mm_lddqu_si128((__m128i const *)(input_bytes + lane_offset));
            _mm_storeu_si128((__m128i *)(output_bytes + lane_offset),
                             _mm_xor_si128(original_u8x16, keystream_vec.xmms[lane_index]));
        }
    }

    for (; produced + STRINGZILLA_AES_BLOCK_LENGTH <= length; produced += STRINGZILLA_AES_BLOCK_LENGTH, ++block_index) {
        __m128i const counter_u8x16 = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index);
        __m128i const original_u8x16 = _mm_lddqu_si128((__m128i const *)(input_bytes + produced));
        __m128i const keystream_u8x16 = sz_aes256_block_encrypt_westmere_(key, counter_u8x16);
        _mm_storeu_si128((__m128i *)(output_bytes + produced), _mm_xor_si128(original_u8x16, keystream_u8x16));
    }

    if (produced != length) {
        __m128i const counter_u8x16 = sz_aes256_counter_block_westmere_(counter_base_u8x16, block_index);
        sz_u128_vec_t keystream_vec;
        keystream_vec.xmm = sz_aes256_block_encrypt_westmere_(key, counter_u8x16);
        for (within_block = 0; produced != length; ++within_block, ++produced)
            output_bytes[produced] = (sz_u8_t)(input_bytes[produced] ^ keystream_vec.u8s[within_block]);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_key_init_westmere(sz_aes256_gcm_key_t *key,
                                                            sz_u8_t const secret[sz_at_least_(32)],
                                                            sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    __m128i subkey_u8x16, power_u8x16;
    sz_size_t power_index;

    sz_aes256_key_init_westmere_(&key->block, secret);
    subkey_u8x16 = sz_ghash_reflect_westmere_(sz_aes256_block_encrypt_westmere_(&key->block, _mm_setzero_si128()));
    power_u8x16 = subkey_u8x16;
    sz_ghash_store_westmere_(power_u8x16, &key->powers[0]);
    for (power_index = 1; power_index != 8; ++power_index) {
        power_u8x16 = sz_ghash_multiply_westmere_(power_u8x16, subkey_u8x16);
        sz_ghash_store_westmere_(power_u8x16, &key->powers[power_index * STRINGZILLA_AES_BLOCK_LENGTH]);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_init_westmere(sz_aes256_gcm_encryptor_t *encryptor,
                                                                  sz_aes256_gcm_key_t const *key,
                                                                  sz_u8_t const nonce[sz_at_least_(12)],
                                                                  sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_westmere_(&encryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_associate_westmere(sz_aes256_gcm_encryptor_t *encryptor,
                                                                       sz_cptr_t text, sz_size_t length,
                                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (encryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_westmere_(&encryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_update_westmere(sz_aes256_gcm_encryptor_t *encryptor,
                                                                    sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                                    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_westmere_(&encryptor->state, text, length, target, sz_aes256_gcm_encrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_digest_westmere(sz_aes256_gcm_encryptor_t *encryptor,
                                                                    sz_u8_t tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, 0)) return sz_overflow_risk_k;
    sz_aes256_gcm_digest_westmere_(&encryptor->state, tag);
    sz_aes256_gcm_end_(&encryptor->state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_init_westmere(sz_aes256_gcm_decryptor_t *decryptor,
                                                                  sz_aes256_gcm_key_t const *key,
                                                                  sz_u8_t const nonce[sz_at_least_(12)],
                                                                  sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_westmere_(&decryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_associate_westmere(sz_aes256_gcm_decryptor_t *decryptor,
                                                                       sz_cptr_t text, sz_size_t length,
                                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (decryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_westmere_(&decryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_update_unverified_westmere(sz_aes256_gcm_decryptor_t *decryptor,
                                                                               sz_cptr_t text, sz_size_t length,
                                                                               sz_ptr_t target, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(decryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_westmere_(&decryptor->state, text, length, target, sz_aes256_gcm_decrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_verify_westmere(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                    sz_u8_t const tag[sz_at_least_(16)],
                                                                    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_aes256_gcm_decryptor_verify_westmere_(decryptor, tag);
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encrypt_westmere(sz_aes256_gcm_key_t const *key,
                                                           sz_u8_t const nonce[sz_at_least_(12)], sz_cptr_t associated,
                                                           sz_size_t associated_length, sz_cptr_t text,
                                                           sz_size_t length, sz_ptr_t target,
                                                           sz_u8_t tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_encryptor_t encryptor;
    sz_aes256_gcm_begin_westmere_(&encryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_westmere_(&encryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_westmere_(&encryptor.state, text, length, target, sz_aes256_gcm_encrypting_k);
    sz_aes256_gcm_digest_westmere_(&encryptor.state, tag);
    sz_aes256_gcm_state_scrub_westmere_(&encryptor.state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decrypt_westmere(sz_aes256_gcm_key_t const *key,
                                                           sz_u8_t const nonce[sz_at_least_(12)], sz_cptr_t associated,
                                                           sz_size_t associated_length, sz_cptr_t text,
                                                           sz_size_t length, sz_ptr_t target,
                                                           sz_u8_t const tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_decryptor_t decryptor;
    sz_status_t verdict;
    sz_aes256_gcm_begin_westmere_(&decryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_westmere_(&decryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_westmere_(&decryptor.state, text, length, target, sz_aes256_gcm_decrypting_k);
    verdict = sz_aes256_gcm_decryptor_verify_westmere_(&decryptor, tag);
    sz_aes256_gcm_state_scrub_westmere_(&decryptor.state);

    return sz_aes256_gcm_decrypt_finish_(verdict, target, length);
}
#endif // STRINGZILLA_FAMILY_CIPHER

#endif // STRINGZILLA_TARGET_WESTMERE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_WESTMERE_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_CIPHER_WESTMERE_H_
