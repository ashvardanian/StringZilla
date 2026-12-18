/**
 *  @file include/stringzilla/cipher/v128relaxed.h
 *  @author Ash Vardanian
 *  @date August 4, 2026
 *  @brief WebAssembly relaxed-SIMD backend for AES-256 in counter and Galois/counter modes.
 *
 *  The round loop stays a loop, for the reason <tt>cipher/v128.h</tt> spells out.
 *
 *  @sa c/stringzilla/cipher.h
 */
#ifndef STRINGZILLA_CIPHER_V128RELAXED_H_
#define STRINGZILLA_CIPHER_V128RELAXED_H_

#include "stringzilla/types.h" // `sz_u8_t`

#if STRINGZILLA_ARCH_WASM_
#if STRINGZILLA_ARCH_WASM_V128RELAXED_

#include "stringzilla/cipher/serial.h" // `sz_aes256_gcm_decrypting_k`, `sz_aes256_gcm_direction_t`
#include "stringzilla/cipher/v128.h"   // `sz_aes256_key_fold_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  Relaxed SIMD adds one usable thing: a swizzle that need not answer zero for an out-of-range
 *  index, which spares the engine a saturating clamp. Thirteen of the substitution box's nineteen
 *  swizzles carry indices provably in zero through fifteen and become relaxed here. The six
 *  antilogarithm lookups stay baseline - they are fed sums past twenty-eight and a deliberately
 *  negative index, and rely on an out-of-range index answering zero, so relaxing them would make
 *  the result engine dependent. Everything with no relaxed opportunity calls the @c _v128 kernel
 *  rather than restating it. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

#pragma region Substitution Box

/**
 *  @brief Evaluates a map linear over GF(2) on all sixteen lanes at once.
 *  @param[in] low_table_u8x16 The map's value on each low nibble.
 *  @param[in] high_table_u8x16 The map's value on each high nibble.
 *  @param[in] bytes_u8x16 The sixteen inputs.
 *  @return In every lane, @p low_table_u8x16 at the byte's low nibble, exclusive-ored with
 *      @p high_table_u8x16 at its high nibble.
 *
 *  Both index vectors are nibbles by construction, so neither swizzle can go out of range and the
 *  relaxed form's implementation-defined case is unreachable.
 */
STRINGZILLA_INLINE v128_t sz_aes256_nibble_map_v128relaxed_(v128_t low_table_u8x16, v128_t high_table_u8x16,
                                                            v128_t bytes_u8x16) {
    v128_t const low_nibbles_u8x16 = wasm_v128_and(bytes_u8x16, wasm_i8x16_splat((sz_i8_t)0x0F));
    v128_t const high_nibbles_u8x16 = wasm_u8x16_shr(bytes_u8x16, 4);
    return wasm_v128_xor(wasm_i8x16_relaxed_swizzle(low_table_u8x16, low_nibbles_u8x16),
                         wasm_i8x16_relaxed_swizzle(high_table_u8x16, high_nibbles_u8x16));
}

/**
 *  @brief Multiplies sixteen pairs of GF(2⁴) elements under x⁴ + x + 1.
 *  @param[in] first_u8x16 One operand per lane, each below sixteen.
 *  @param[in] second_u8x16 The other operand per lane, each below sixteen.
 *  @return The product per lane.
 *
 *  The two logarithm lookups take nibbles and may be relaxed.
 */
STRINGZILLA_INLINE v128_t sz_aes256_nibble_multiply_v128relaxed_(v128_t first_u8x16, v128_t second_u8x16) {
    v128_t const logarithm_table_u8x16 = wasm_v128_load(sz_aes256_nibble_logarithm_v128_());
    v128_t const exponent_low_table_u8x16 = wasm_v128_load(sz_aes256_nibble_exponent_low_v128_());
    v128_t const exponent_high_table_u8x16 = wasm_v128_load(sz_aes256_nibble_exponent_high_v128_());
    v128_t const logarithm_sum_u8x16 = wasm_i8x16_add(wasm_i8x16_relaxed_swizzle(logarithm_table_u8x16, first_u8x16),
                                                      wasm_i8x16_relaxed_swizzle(logarithm_table_u8x16, second_u8x16));
    return wasm_v128_xor(
        wasm_i8x16_swizzle(exponent_low_table_u8x16, logarithm_sum_u8x16),
        wasm_i8x16_swizzle(exponent_high_table_u8x16, wasm_i8x16_sub(logarithm_sum_u8x16, wasm_i8x16_splat(16))));
}

/**
 *  @brief Applies the substitution box of FIPS 197 to all sixteen bytes of a block.
 *  @param[in] bytes_u8x16 The sixteen inputs.
 *  @return The substituted bytes.
 *
 *  The same tower-field construction the @c _v128 kernel uses, with every provably in-range swizzle
 *  taken in its relaxed form.
 */
STRINGZILLA_INLINE v128_t sz_aes256_substitute_v128relaxed_(v128_t bytes_u8x16) {
    v128_t const mapped_u8x16 = sz_aes256_nibble_map_v128relaxed_(wasm_v128_load(sz_aes256_tower_forward_low_v128_()),
                                                                  wasm_v128_load(sz_aes256_tower_forward_high_v128_()),
                                                                  bytes_u8x16);
    v128_t const high_nibbles_u8x16 = wasm_u8x16_shr(mapped_u8x16, 4);
    v128_t const low_nibbles_u8x16 = wasm_v128_and(mapped_u8x16, wasm_i8x16_splat((sz_i8_t)0x0F));

    // The tower field's norm, high² × N ⊕ high × low ⊕ low², is what has to be inverted in GF(2⁴).
    v128_t const high_scaled_u8x16 = wasm_i8x16_relaxed_swizzle(wasm_v128_load(sz_aes256_nibble_square_scaled_v128_()),
                                                                high_nibbles_u8x16);
    v128_t const crossed_u8x16 = sz_aes256_nibble_multiply_v128relaxed_(high_nibbles_u8x16, low_nibbles_u8x16);
    v128_t const low_squared_u8x16 = wasm_i8x16_relaxed_swizzle(wasm_v128_load(sz_aes256_nibble_square_v128_()),
                                                                low_nibbles_u8x16);
    v128_t const tower_norm_u8x16 = wasm_v128_xor(wasm_v128_xor(high_scaled_u8x16, crossed_u8x16), low_squared_u8x16);
    v128_t const tower_norm_inverse_u8x16 = wasm_i8x16_relaxed_swizzle(wasm_v128_load(sz_aes256_nibble_inverse_v128_()),
                                                                       tower_norm_u8x16);

    v128_t const high_inverse_u8x16 = sz_aes256_nibble_multiply_v128relaxed_(high_nibbles_u8x16,
                                                                             tower_norm_inverse_u8x16);
    v128_t const low_inverse_u8x16 = sz_aes256_nibble_multiply_v128relaxed_(
        wasm_v128_xor(high_nibbles_u8x16, low_nibbles_u8x16), tower_norm_inverse_u8x16);
    return wasm_v128_xor(
        wasm_i8x16_relaxed_swizzle(wasm_v128_load(sz_aes256_substituted_low_v128_()), low_inverse_u8x16),
        wasm_i8x16_relaxed_swizzle(wasm_v128_load(sz_aes256_substituted_high_v128_()), high_inverse_u8x16));
}

#pragma endregion Substitution Box

#pragma region Key Schedule

/**
 *  @brief Builds the schedule's rotated and substituted word against a round constant.
 *  @param[in] previous_u8x16 The four schedule words immediately before the new quadruple.
 *  @param[in] round_constant The round constant for this step.
 *  @return The finished word, broadcast across all four lanes.
 */
STRINGZILLA_INLINE v128_t sz_aes256_key_turn_v128relaxed_(v128_t previous_u8x16, sz_u8_t round_constant) {
    v128_t const last_word_u8x16 = wasm_i32x4_shuffle(previous_u8x16, previous_u8x16, 3, 3, 3, 3);
    v128_t const rotated_u8x16 = wasm_i8x16_shuffle(last_word_u8x16, last_word_u8x16, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11,
                                                    8, 13, 14, 15, 12);
    return wasm_v128_xor(sz_aes256_substitute_v128relaxed_(rotated_u8x16), wasm_i32x4_splat((sz_i32_t)round_constant));
}

/**
 *  @brief Builds the schedule's plainly substituted word, the step an AES-256 schedule interleaves.
 *  @param[in] previous_u8x16 The four schedule words immediately before the new quadruple.
 *  @return The finished word, broadcast across all four lanes.
 */
STRINGZILLA_INLINE v128_t sz_aes256_key_half_turn_v128relaxed_(v128_t previous_u8x16) {
    return sz_aes256_substitute_v128relaxed_(wasm_i32x4_shuffle(previous_u8x16, previous_u8x16, 3, 3, 3, 3));
}

STRINGZILLA_INLINE void sz_aes256_key_init_v128relaxed_(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)]) {
    v128_t even_round_key_u8x16 = wasm_v128_load(secret);
    v128_t odd_round_key_u8x16 = wasm_v128_load(secret + 16);

    // An AES-256 schedule alternates two steps: a rotated substitution against a round constant, and
    // a plain substitution. Seven of the first and six of the second follow the two round keys the
    // secret supplies, and each fold turns one substituted word into a whole round key.
    wasm_v128_store(&key->round_keys[0], even_round_key_u8x16);
    wasm_v128_store(&key->round_keys[4], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x01));
    wasm_v128_store(&key->round_keys[8], even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_v128_(odd_round_key_u8x16,
                                                   sz_aes256_key_half_turn_v128relaxed_(even_round_key_u8x16));
    wasm_v128_store(&key->round_keys[12], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x02));
    wasm_v128_store(&key->round_keys[16], even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_v128_(odd_round_key_u8x16,
                                                   sz_aes256_key_half_turn_v128relaxed_(even_round_key_u8x16));
    wasm_v128_store(&key->round_keys[20], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x04));
    wasm_v128_store(&key->round_keys[24], even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_v128_(odd_round_key_u8x16,
                                                   sz_aes256_key_half_turn_v128relaxed_(even_round_key_u8x16));
    wasm_v128_store(&key->round_keys[28], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x08));
    wasm_v128_store(&key->round_keys[32], even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_v128_(odd_round_key_u8x16,
                                                   sz_aes256_key_half_turn_v128relaxed_(even_round_key_u8x16));
    wasm_v128_store(&key->round_keys[36], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x10));
    wasm_v128_store(&key->round_keys[40], even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_v128_(odd_round_key_u8x16,
                                                   sz_aes256_key_half_turn_v128relaxed_(even_round_key_u8x16));
    wasm_v128_store(&key->round_keys[44], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x20));
    wasm_v128_store(&key->round_keys[48], even_round_key_u8x16);
    odd_round_key_u8x16 = sz_aes256_key_fold_v128_(odd_round_key_u8x16,
                                                   sz_aes256_key_half_turn_v128relaxed_(even_round_key_u8x16));
    wasm_v128_store(&key->round_keys[52], odd_round_key_u8x16);
    even_round_key_u8x16 = sz_aes256_key_fold_v128_(even_round_key_u8x16,
                                                    sz_aes256_key_turn_v128relaxed_(odd_round_key_u8x16, 0x40));
    wasm_v128_store(&key->round_keys[56], even_round_key_u8x16);
}

#if STRINGZILLA_TARGET_V128RELAXED

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_key_init_v128relaxed(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)],
                                                           sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_key_init_v128relaxed_(key, secret);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion Key Schedule

#pragma region Block Encryption

/**
 *  @brief Encrypts one block with the expanded schedule.
 *  @param[in] key The expanded schedule.
 *  @param[in] block_u8x16 The plaintext block.
 *  @return The ciphertext block.
 */
STRINGZILLA_INLINE v128_t sz_aes256_block_encrypt_v128relaxed_(sz_aes256_key_t const *key, v128_t block_u8x16) {
    sz_size_t round_index;
    block_u8x16 = wasm_v128_xor(block_u8x16, sz_aes256_round_key_v128_(key, 0));
    for (round_index = 1; round_index != 14; ++round_index)
        block_u8x16 = wasm_v128_xor(
            sz_aes256_mix_columns_v128_(sz_aes256_shift_rows_v128_(sz_aes256_substitute_v128relaxed_(block_u8x16))),
            sz_aes256_round_key_v128_(key, round_index));
    return wasm_v128_xor(sz_aes256_shift_rows_v128_(sz_aes256_substitute_v128relaxed_(block_u8x16)),
                         sz_aes256_round_key_v128_(key, 14));
}

#pragma endregion Block Encryption

#pragma region Counter Mode

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_ctr_xor_v128relaxed(sz_aes256_key_t const *key,
                                                          sz_u8_t const nonce[sz_at_least_(12)], sz_u64_t byte_offset,
                                                          sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_assert_no_overlap_(target, length, text, length);

    // Bytes past this nonce's last block continue under the next one, in a call of their own
    sz_u8_t carried_nonce[12];
    sz_size_t const reach = sz_aes256_ctr_carry_(nonce, byte_offset, length, carried_nonce);
    if (reach != length)
        sz_unused_(sz_aes256_ctr_xor_v128relaxed(key, nonce, byte_offset + reach, text + reach, length - reach,
                                                 target + reach, stream));
    nonce = carried_nonce, length = reach;

    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)target;
    v128_t const counter_base_u8x16 = sz_aes256_counter_base_v128_(nonce);
    sz_u32_t block_index = (sz_u32_t)(byte_offset / STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t within_block = (sz_size_t)(byte_offset % STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t produced = 0;

    // A start that is not block aligned generates its first block whole and discards the leading bytes.
    if (within_block != 0 && length != 0) {
        sz_u128_vec_t keystream_vec;

        keystream_vec.v128 = sz_aes256_block_encrypt_v128relaxed_(
            key, sz_aes256_counter_block_v128_(counter_base_u8x16, block_index));

        for (; within_block != STRINGZILLA_AES_BLOCK_LENGTH && produced != length; ++within_block, ++produced)
            output_bytes[produced] = (sz_u8_t)(input_bytes[produced] ^ keystream_vec.u8s[within_block]);
        ++block_index;
    }

    for (; produced + STRINGZILLA_AES_BLOCK_LENGTH <= length; produced += STRINGZILLA_AES_BLOCK_LENGTH, ++block_index) {
        v128_t const original_u8x16 = wasm_v128_load(input_bytes + produced);
        v128_t const keystream_u8x16 = sz_aes256_block_encrypt_v128relaxed_(
            key, sz_aes256_counter_block_v128_(counter_base_u8x16, block_index));
        wasm_v128_store(output_bytes + produced, wasm_v128_xor(original_u8x16, keystream_u8x16));
    }

    if (produced != length) {
        sz_u128_vec_t keystream_vec;
        keystream_vec.v128 = sz_aes256_block_encrypt_v128relaxed_(
            key, sz_aes256_counter_block_v128_(counter_base_u8x16, block_index));
        for (within_block = 0; produced != length; ++within_block, ++produced)
            output_bytes[produced] = (sz_u8_t)(input_bytes[produced] ^ keystream_vec.u8s[within_block]);
    }
    return sz_success_k;
}

#pragma endregion Counter Mode

#pragma region Galois Hashing

STRINGZILLA_API sz_status_t sz_aes256_gcm_key_init_v128relaxed(sz_aes256_gcm_key_t *key,
                                                               sz_u8_t const secret[sz_at_least_(32)],
                                                               sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    v128_t subkey_u8x16, power_u8x16;
    sz_size_t power_index;

    sz_aes256_key_init_v128relaxed_(&key->block, secret);
    subkey_u8x16 = sz_aes256_block_encrypt_v128relaxed_(&key->block, wasm_u64x2_splat(0));
    power_u8x16 = subkey_u8x16;
    wasm_v128_store(&key->powers[0], power_u8x16);
    for (power_index = 1; power_index != 8; ++power_index) {
        power_u8x16 = sz_ghash_multiply_v128_(power_u8x16, subkey_u8x16);
        wasm_v128_store(&key->powers[power_index * STRINGZILLA_AES_BLOCK_LENGTH], power_u8x16);
    }
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion Galois Hashing

#pragma region Streaming Interface

/** Prepares the payload both directions share: counter block, tag mask and empty carries. */
STRINGZILLA_INLINE void sz_aes256_gcm_begin_v128relaxed_(sz_aes256_gcm_state_t *state, sz_aes256_gcm_key_t const *key,
                                                         sz_u8_t const nonce[sz_at_least_(12)]) {
    v128_t initial_u8x16;

    state->key = *key;

    // With a twelve-byte nonce the initial counter block is the nonce followed by a one, and the value
    // encrypted under it masks the finished hash. Data blocks start one past it.
    initial_u8x16 = sz_aes256_counter_block_v128_(sz_aes256_counter_base_v128_(nonce), 1u);
    wasm_v128_store(state->tag_mask, sz_aes256_block_encrypt_v128relaxed_(&state->key.block, initial_u8x16));
    wasm_v128_store(state->counter, initial_u8x16);
    wasm_v128_store(state->accumulator, wasm_u64x2_splat(0));
    wasm_v128_store(state->partial, wasm_u64x2_splat(0));
    wasm_v128_store(state->keystream, wasm_u64x2_splat(0));

    state->associated_length = 0;
    state->text_length = 0;
    state->buffered = 0;
    state->keystream_used = STRINGZILLA_AES_BLOCK_LENGTH; // ? Forces the first message byte to derive a fresh block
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
 *  block, then whole blocks, then a trailing block that the next chunk will resume.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_transform_v128relaxed_(sz_aes256_gcm_state_t *state, sz_cptr_t text,
                                                             sz_size_t length, sz_ptr_t output,
                                                             sz_aes256_gcm_direction_t direction) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)output;
    v128_t const subkey_u8x16 = wasm_v128_load(state->key.powers);
    sz_u128_vec_t counter_vec;
    v128_t accumulator_u8x16;
    sz_u32_t block_index;
    sz_size_t produced = 0, byte_index;
    sz_assert_no_overlap_(output, length, text, length);

    if (length == 0) return;
    accumulator_u8x16 = wasm_v128_load(state->accumulator);

    // Associated data ends the moment the first message byte arrives, and its tail needs padding.
    if (state->text_length == 0 && state->buffered != 0) {
        sz_u128_vec_t padded_vec;
        padded_vec.v128 = wasm_v128_load(state->partial);
        for (byte_index = state->buffered; byte_index != STRINGZILLA_AES_BLOCK_LENGTH; ++byte_index)
            padded_vec.u8s[byte_index] = 0;
        accumulator_u8x16 = sz_ghash_absorb_v128_(accumulator_u8x16, padded_vec.v128, subkey_u8x16);
        state->buffered = 0;
    }

    counter_vec.v128 = wasm_v128_load(state->counter);
    block_index = sz_u32_bytes_reverse(counter_vec.u32s[3]);

    if (state->keystream_used != STRINGZILLA_AES_BLOCK_LENGTH) {
        sz_size_t const available_bytes = STRINGZILLA_AES_BLOCK_LENGTH - state->keystream_used;
        sz_size_t const taken_bytes = length < available_bytes ? length : available_bytes;
        accumulator_u8x16 = sz_aes256_gcm_spend_v128_(state, input_bytes, output_bytes, taken_bytes, accumulator_u8x16,
                                                      subkey_u8x16, direction);
        produced = taken_bytes;
    }

    for (; produced + STRINGZILLA_AES_BLOCK_LENGTH <= length; produced += STRINGZILLA_AES_BLOCK_LENGTH) {
        v128_t const original_u8x16 = wasm_v128_load(input_bytes + produced);
        v128_t counter_block_u8x16, keystream_u8x16, transformed_u8x16, ciphertext_u8x16;
        block_index += 1;
        counter_block_u8x16 = sz_aes256_counter_block_v128_(counter_vec.v128, block_index);
        keystream_u8x16 = sz_aes256_block_encrypt_v128relaxed_(&state->key.block, counter_block_u8x16);
        transformed_u8x16 = wasm_v128_xor(original_u8x16, keystream_u8x16);
        ciphertext_u8x16 = direction == sz_aes256_gcm_decrypting_k ? original_u8x16 : transformed_u8x16;
        wasm_v128_store(output_bytes + produced, transformed_u8x16);
        accumulator_u8x16 = sz_ghash_absorb_v128_(accumulator_u8x16, ciphertext_u8x16, subkey_u8x16);
    }

    if (produced != length) {
        v128_t counter_block_u8x16, keystream_u8x16;
        block_index += 1;
        counter_block_u8x16 = sz_aes256_counter_block_v128_(counter_vec.v128, block_index);
        keystream_u8x16 = sz_aes256_block_encrypt_v128relaxed_(&state->key.block, counter_block_u8x16);
        wasm_v128_store(state->keystream, keystream_u8x16);
        state->keystream_used = 0;
        accumulator_u8x16 = sz_aes256_gcm_spend_v128_(state, input_bytes + produced, output_bytes + produced,
                                                      length - produced, accumulator_u8x16, subkey_u8x16, direction);
    }

    state->text_length += length;
    wasm_v128_store(state->accumulator, accumulator_u8x16);
    wasm_v128_store(state->counter, sz_aes256_counter_block_v128_(counter_vec.v128, block_index));
}

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_init_v128relaxed(sz_aes256_gcm_encryptor_t *encryptor,
                                                                     sz_aes256_gcm_key_t const *key,
                                                                     sz_u8_t const nonce[sz_at_least_(12)],
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_v128relaxed_(&encryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_associate_v128relaxed(sz_aes256_gcm_encryptor_t *encryptor,
                                                                          sz_cptr_t text, sz_size_t length,
                                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (encryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_v128_(&encryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_update_v128relaxed(sz_aes256_gcm_encryptor_t *encryptor,
                                                                       sz_cptr_t text, sz_size_t length,
                                                                       sz_ptr_t target, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_v128relaxed_(&encryptor->state, text, length, target, sz_aes256_gcm_encrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_digest_v128relaxed(sz_aes256_gcm_encryptor_t *encryptor,
                                                                       sz_u8_t tag[sz_at_least_(16)],
                                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, 0)) return sz_overflow_risk_k;
    sz_aes256_gcm_digest_v128_(&encryptor->state, tag);
    sz_aes256_gcm_end_(&encryptor->state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_init_v128relaxed(sz_aes256_gcm_decryptor_t *decryptor,
                                                                     sz_aes256_gcm_key_t const *key,
                                                                     sz_u8_t const nonce[sz_at_least_(12)],
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_v128relaxed_(&decryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_associate_v128relaxed(sz_aes256_gcm_decryptor_t *decryptor,
                                                                          sz_cptr_t text, sz_size_t length,
                                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (decryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_v128_(&decryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_update_unverified_v128relaxed(sz_aes256_gcm_decryptor_t *decryptor,
                                                                                  sz_cptr_t text, sz_size_t length,
                                                                                  sz_ptr_t target, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(decryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_v128relaxed_(&decryptor->state, text, length, target, sz_aes256_gcm_decrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_verify_v128relaxed(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                       sz_u8_t const tag[sz_at_least_(16)],
                                                                       sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_aes256_gcm_decryptor_verify_v128_(decryptor, tag);
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion Streaming Interface

#pragma region One Shot Interface

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_gcm_encrypt_v128relaxed(sz_aes256_gcm_key_t const *key,
                                                              sz_u8_t const nonce[sz_at_least_(12)],
                                                              sz_cptr_t associated, sz_size_t associated_length,
                                                              sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                              sz_u8_t tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_encryptor_t encryptor;
    sz_aes256_gcm_begin_v128relaxed_(&encryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_v128_(&encryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_v128relaxed_(&encryptor.state, text, length, target, sz_aes256_gcm_encrypting_k);
    sz_aes256_gcm_digest_v128_(&encryptor.state, tag);
    sz_aes256_gcm_state_scrub_v128_(&encryptor.state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decrypt_v128relaxed(sz_aes256_gcm_key_t const *key,
                                                              sz_u8_t const nonce[sz_at_least_(12)],
                                                              sz_cptr_t associated, sz_size_t associated_length,
                                                              sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                              sz_u8_t const tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_decryptor_t decryptor;
    sz_status_t verdict;
    sz_aes256_gcm_begin_v128relaxed_(&decryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_v128_(&decryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_v128relaxed_(&decryptor.state, text, length, target, sz_aes256_gcm_decrypting_k);
    verdict = sz_aes256_gcm_decryptor_verify_v128_(&decryptor, tag);
    sz_aes256_gcm_state_scrub_v128_(&decryptor.state);

    return sz_aes256_gcm_decrypt_finish_(verdict, target, length);
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion One Shot Interface

#endif // STRINGZILLA_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_WASM_V128RELAXED_
#endif // STRINGZILLA_ARCH_WASM_

#endif // STRINGZILLA_CIPHER_V128RELAXED_H_
