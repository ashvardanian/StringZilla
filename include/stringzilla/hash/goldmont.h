/**
 *  @file include/stringzilla/hash/goldmont.h
 *  @author Ash Vardanian
 *  @date October 6, 2025
 *  @brief Goldmont (SHA-NI) backend for string hashing and checksums.
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_GOLDMONT_H_
#define STRINGZILLA_HASH_GOLDMONT_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_GOLDMONT_

#include "stringzilla/hash/serial.h" // `sz_sha256_round_constants_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sha"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("sse3", "ssse3", "sse4.1", "sha")
#endif

/**
 *  @brief Process a single 512-bit (64-byte) block of data using SHA256 with SHA-NI intrinsics.
 *  @param[in,out] hash Pointer to 8x 32-bit hash values, modified in place.
 *  @param[in] block Pointer to 64-byte message block.
 */
STRINGZILLA_INLINE void sz_sha256_process_block_goldmont_(
    sz_u32_t hash[sz_at_least_(8)], sz_u8_t const block[sz_at_least_(STRINGZILLA_SHA256_BLOCK_LENGTH)]) {
    sz_u32_t const *round_constants = sz_sha256_round_constants_();

    // Load and byte-swap the first 16 words (big-endian) using SSE
    __m128i const bswap_mask_u8x16 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    __m128i msg0_u32x4 = _mm_shuffle_epi8(_mm_lddqu_si128((__m128i const *)&block[0]), bswap_mask_u8x16);
    __m128i msg1_u32x4 = _mm_shuffle_epi8(_mm_lddqu_si128((__m128i const *)&block[16]), bswap_mask_u8x16);
    __m128i msg2_u32x4 = _mm_shuffle_epi8(_mm_lddqu_si128((__m128i const *)&block[32]), bswap_mask_u8x16);
    __m128i msg3_u32x4 = _mm_shuffle_epi8(_mm_lddqu_si128((__m128i const *)&block[48]), bswap_mask_u8x16);

    // Load initial hash values and pack into SHA-NI state format
    // SHA-NI uses ABEF/CDGH layout instead of ABCD/EFGH
    __m128i state0_u32x4 = _mm_lddqu_si128((__m128i const *)&hash[0]); // A B C D
    __m128i state1_u32x4 = _mm_lddqu_si128((__m128i const *)&hash[4]); // E F G H
    __m128i perm_u32x4 = _mm_shuffle_epi32(state0_u32x4, 0xB1);        // CDAB
    state1_u32x4 = _mm_shuffle_epi32(state1_u32x4, 0x1B);              // HGFE
    state0_u32x4 = _mm_alignr_epi8(perm_u32x4, state1_u32x4, 8);       // ABEF
    state1_u32x4 = _mm_blend_epi16(state1_u32x4, perm_u32x4, 0xF0);    // CDGH

    __m128i state0_saved_u32x4 = state0_u32x4;
    __m128i state1_saved_u32x4 = state1_u32x4;

    // Rounds 0-3
    __m128i round_input_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[0]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);

    // Rounds 4-7
    round_input_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[4]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg0_u32x4 = _mm_sha256msg1_epu32(msg0_u32x4, msg1_u32x4);

    // Rounds 8-11
    round_input_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[8]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg1_u32x4 = _mm_sha256msg1_epu32(msg1_u32x4, msg2_u32x4);

    // Rounds 12-15
    round_input_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[12]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg0_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_alignr_epi8(msg3_u32x4, msg2_u32x4, 4));
    msg0_u32x4 = _mm_sha256msg2_epu32(msg0_u32x4, msg3_u32x4);
    msg2_u32x4 = _mm_sha256msg1_epu32(msg2_u32x4, msg3_u32x4);

    // Rounds 16-19
    round_input_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[16]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg1_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_alignr_epi8(msg0_u32x4, msg3_u32x4, 4));
    msg1_u32x4 = _mm_sha256msg2_epu32(msg1_u32x4, msg0_u32x4);
    msg3_u32x4 = _mm_sha256msg1_epu32(msg3_u32x4, msg0_u32x4);

    // Rounds 20-23
    round_input_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[20]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg2_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_alignr_epi8(msg1_u32x4, msg0_u32x4, 4));
    msg2_u32x4 = _mm_sha256msg2_epu32(msg2_u32x4, msg1_u32x4);
    msg0_u32x4 = _mm_sha256msg1_epu32(msg0_u32x4, msg1_u32x4);

    // Rounds 24-27
    round_input_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[24]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg3_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_alignr_epi8(msg2_u32x4, msg1_u32x4, 4));
    msg3_u32x4 = _mm_sha256msg2_epu32(msg3_u32x4, msg2_u32x4);
    msg1_u32x4 = _mm_sha256msg1_epu32(msg1_u32x4, msg2_u32x4);

    // Rounds 28-31
    round_input_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[28]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg0_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_alignr_epi8(msg3_u32x4, msg2_u32x4, 4));
    msg0_u32x4 = _mm_sha256msg2_epu32(msg0_u32x4, msg3_u32x4);
    msg2_u32x4 = _mm_sha256msg1_epu32(msg2_u32x4, msg3_u32x4);

    // Rounds 32-35
    round_input_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[32]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg1_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_alignr_epi8(msg0_u32x4, msg3_u32x4, 4));
    msg1_u32x4 = _mm_sha256msg2_epu32(msg1_u32x4, msg0_u32x4);
    msg3_u32x4 = _mm_sha256msg1_epu32(msg3_u32x4, msg0_u32x4);

    // Rounds 36-39
    round_input_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[36]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg2_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_alignr_epi8(msg1_u32x4, msg0_u32x4, 4));
    msg2_u32x4 = _mm_sha256msg2_epu32(msg2_u32x4, msg1_u32x4);
    msg0_u32x4 = _mm_sha256msg1_epu32(msg0_u32x4, msg1_u32x4);

    // Rounds 40-43
    round_input_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[40]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg3_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_alignr_epi8(msg2_u32x4, msg1_u32x4, 4));
    msg3_u32x4 = _mm_sha256msg2_epu32(msg3_u32x4, msg2_u32x4);
    msg1_u32x4 = _mm_sha256msg1_epu32(msg1_u32x4, msg2_u32x4);

    // Rounds 44-47
    round_input_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[44]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg0_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_alignr_epi8(msg3_u32x4, msg2_u32x4, 4));
    msg0_u32x4 = _mm_sha256msg2_epu32(msg0_u32x4, msg3_u32x4);
    msg2_u32x4 = _mm_sha256msg1_epu32(msg2_u32x4, msg3_u32x4);

    // Rounds 48-51
    round_input_u32x4 = _mm_add_epi32(msg0_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[48]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg1_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_alignr_epi8(msg0_u32x4, msg3_u32x4, 4));
    msg1_u32x4 = _mm_sha256msg2_epu32(msg1_u32x4, msg0_u32x4);
    msg3_u32x4 = _mm_sha256msg1_epu32(msg3_u32x4, msg0_u32x4);

    // Rounds 52-55
    round_input_u32x4 = _mm_add_epi32(msg1_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[52]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg2_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_alignr_epi8(msg1_u32x4, msg0_u32x4, 4));
    msg2_u32x4 = _mm_sha256msg2_epu32(msg2_u32x4, msg1_u32x4);

    // Rounds 56-59
    round_input_u32x4 = _mm_add_epi32(msg2_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[56]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);
    msg3_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_alignr_epi8(msg2_u32x4, msg1_u32x4, 4));
    msg3_u32x4 = _mm_sha256msg2_epu32(msg3_u32x4, msg2_u32x4);

    // Rounds 60-63
    round_input_u32x4 = _mm_add_epi32(msg3_u32x4, _mm_lddqu_si128((__m128i const *)&round_constants[60]));
    state1_u32x4 = _mm_sha256rnds2_epu32(state1_u32x4, state0_u32x4, round_input_u32x4);
    round_input_u32x4 = _mm_shuffle_epi32(round_input_u32x4, 0x0E);
    state0_u32x4 = _mm_sha256rnds2_epu32(state0_u32x4, state1_u32x4, round_input_u32x4);

    // Add compressed chunk to current hash value
    state0_u32x4 = _mm_add_epi32(state0_u32x4, state0_saved_u32x4);
    state1_u32x4 = _mm_add_epi32(state1_u32x4, state1_saved_u32x4);

    // Unpack from SHA-NI state format (ABEF/CDGH) back to ABCD/EFGH
    perm_u32x4 = _mm_shuffle_epi32(state0_u32x4, 0x1B);             // FEBA
    state1_u32x4 = _mm_shuffle_epi32(state1_u32x4, 0xB1);           // GHCD
    state0_u32x4 = _mm_blend_epi16(perm_u32x4, state1_u32x4, 0xF0); // ABCD
    state1_u32x4 = _mm_alignr_epi8(state1_u32x4, perm_u32x4, 8);    // EFGH

    // Store hash values
    _mm_storeu_si128((__m128i *)&hash[0], state0_u32x4);
    _mm_storeu_si128((__m128i *)&hash[4], state1_u32x4);
}

#if STRINGZILLA_TARGET_GOLDMONT

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_sha256_state_init_goldmont(sz_sha256_state_t *state_ptr, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Vectorize the load/store of 8x u32s using 2x 128-bit SSE loads
    sz_u32_t const *initial_hash = sz_sha256_initial_hash_();
    _mm_storeu_si128((__m128i *)&state_ptr->hash[0], _mm_lddqu_si128((__m128i const *)&initial_hash[0]));
    _mm_storeu_si128((__m128i *)&state_ptr->hash[4], _mm_lddqu_si128((__m128i const *)&initial_hash[4]));
    state_ptr->block_length = 0, state_ptr->total_length = 0;
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE void sz_sha256_state_update_goldmont_(sz_sha256_state_t *state_ptr, sz_cptr_t data,
                                                         sz_size_t length) {
    sz_u8_t const *input = (sz_u8_t const *)data;
    sz_size_t const current_block_index = state_ptr->block_length / STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const final_block_index = (state_ptr->block_length + length) / STRINGZILLA_SHA256_BLOCK_LENGTH;
    int const stays_in_the_block = current_block_index == final_block_index;
    int const fills_the_block = (state_ptr->block_length + length) % STRINGZILLA_SHA256_BLOCK_LENGTH == 0;

    state_ptr->total_length += length;

    // Fast path: stays in same block and doesn't fill it
    if (stays_in_the_block && !fills_the_block) {
        for (; length; --length, ++state_ptr->block_length, ++input) state_ptr->block[state_ptr->block_length] = *input;
        return;
    }

    // Calculate head, body, and tail lengths
    sz_size_t const head_length = (STRINGZILLA_SHA256_BLOCK_LENGTH - state_ptr->block_length) %
                                  STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const tail_length = (state_ptr->block_length + length) % STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const body_length = length - head_length - tail_length;

    // Copy hash to aligned local buffer
    sz_align_(16) sz_u32_t hash[8];
    _mm_store_si128((__m128i *)&hash[0], _mm_lddqu_si128((__m128i const *)&state_ptr->hash[0]));
    _mm_store_si128((__m128i *)&hash[4], _mm_lddqu_si128((__m128i const *)&state_ptr->hash[4]));

    // Process head to complete the current block
    if (head_length) {
        for (sz_size_t byte_index = 0; byte_index < head_length; ++byte_index)
            state_ptr->block[state_ptr->block_length++] = input[byte_index];
        sz_sha256_process_block_goldmont_(hash, state_ptr->block);
        state_ptr->block_length = 0;
        input += head_length;
    }

    // Process body (complete aligned blocks)
    for (sz_size_t processed = 0; processed < body_length;
         processed += STRINGZILLA_SHA256_BLOCK_LENGTH, input += STRINGZILLA_SHA256_BLOCK_LENGTH)
        sz_sha256_process_block_goldmont_(hash, input);

    // Process tail (remaining bytes into block buffer)
    for (sz_size_t byte_index = 0; byte_index < tail_length; ++byte_index)
        state_ptr->block[byte_index] = input[byte_index];
    state_ptr->block_length = tail_length;

    // Copy hash back
    _mm_storeu_si128((__m128i *)&state_ptr->hash[0], _mm_load_si128((__m128i const *)&hash[0]));
    _mm_storeu_si128((__m128i *)&state_ptr->hash[4], _mm_load_si128((__m128i const *)&hash[4]));
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_sha256_state_update_goldmont(sz_sha256_state_t *state_ptr, sz_cptr_t text,
                                                            sz_size_t length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_update_goldmont_(state_ptr, text, length);
    return sz_success_k;
}

STRINGZILLA_INLINE void sz_sha256_state_digest_goldmont_(
    sz_sha256_state_t const *state_ptr, sz_u8_t digest[sz_at_least_(STRINGZILLA_SHA256_DIGEST_LENGTH)]) {
    // Create a copy of the state for padding
    sz_sha256_state_t state = *state_ptr;

    // Append the '1' bit (0x80 byte) after the message
    state.block[state.block_length++] = 0x80;

    // If there's not enough room for the 64-bit length, pad this block and process it
    if (state.block_length > 56) {
        // Zero remaining bytes using 128-bit vectorized writes
        sz_size_t remaining = STRINGZILLA_SHA256_BLOCK_LENGTH - state.block_length;
        sz_size_t xmm_bytes = (remaining / 16) * 16;
        for (sz_size_t byte_index = 0; byte_index < xmm_bytes; byte_index += 16)
            _mm_storeu_si128((__m128i *)&state.block[state.block_length + byte_index], _mm_setzero_si128());
        for (sz_size_t byte_index = xmm_bytes; byte_index < remaining; ++byte_index)
            state.block[state.block_length + byte_index] = 0;
        sz_sha256_process_block_goldmont_(state.hash, state.block);
        state.block_length = 0;
    }

    // Pad with zeros until we have 56 bytes
    sz_size_t remaining = 56 - state.block_length;
    sz_size_t xmm_bytes = (remaining / 16) * 16;

    for (sz_size_t byte_index = 0; byte_index < xmm_bytes; byte_index += 16)
        _mm_storeu_si128((__m128i *)&state.block[state.block_length + byte_index], _mm_setzero_si128());

    for (sz_size_t byte_index = xmm_bytes; byte_index < remaining; ++byte_index)
        state.block[state.block_length + byte_index] = 0;
    state.block_length = 56;

    // Append the message length in bits as a 64-bit big-endian integer
    sz_u64_t bit_length = state.total_length * 8;
    state.block[56] = (sz_u8_t)(bit_length >> 56);
    state.block[57] = (sz_u8_t)(bit_length >> 48);
    state.block[58] = (sz_u8_t)(bit_length >> 40);
    state.block[59] = (sz_u8_t)(bit_length >> 32);
    state.block[60] = (sz_u8_t)(bit_length >> 24);
    state.block[61] = (sz_u8_t)(bit_length >> 16);
    state.block[62] = (sz_u8_t)(bit_length >> 8);
    state.block[63] = (sz_u8_t)(bit_length >> 0);

    // Process the final block
    sz_sha256_process_block_goldmont_(state.hash, state.block);

    // Produce the final hash digest in big-endian format
    for (sz_size_t lane_index = 0; lane_index < 8; ++lane_index) {
        digest[lane_index * 4 + 0] = (sz_u8_t)(state.hash[lane_index] >> 24);
        digest[lane_index * 4 + 1] = (sz_u8_t)(state.hash[lane_index] >> 16);
        digest[lane_index * 4 + 2] = (sz_u8_t)(state.hash[lane_index] >> 8);
        digest[lane_index * 4 + 3] = (sz_u8_t)(state.hash[lane_index] >> 0);
    }
}

STRINGZILLA_API sz_status_t sz_sha256_state_digest_goldmont(
    sz_sha256_state_t const *state_ptr, sz_u8_t digest[sz_at_least_(STRINGZILLA_SHA256_DIGEST_LENGTH)],
    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_digest_goldmont_(state_ptr, digest);
    return sz_success_k;
}

/*  SHA-NI compresses one message at a time — its state layout is fixed and there is no
 *  lane-parallel form — so this tier has no wide kernel to offer. It exists so a CPU with SHA-NI
 *  but no AVX2 still reaches the hardware compressor for batched work instead of falling back to
 *  the serial one. */

STRINGZILLA_API sz_status_t sz_sha256_multistate_update_goldmont(sz_sha256_state_t *states,
                                                                 sz_strings_view_t const *texts, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t block_start = 0; block_start < texts->count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(texts, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position)
            sz_sha256_state_update_goldmont_(&states[block_start + position], views[position].start,
                                             views[position].length);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_digest_goldmont(sz_sha256_state_t const *states,
                                                                 sz_size_t states_count, sz_u8_t *digests,
                                                                 sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    for (sz_size_t lane_index = 0; lane_index != states_count; ++lane_index)
        sz_sha256_state_digest_goldmont_(&states[lane_index], &digests[lane_index * STRINGZILLA_SHA256_DIGEST_LENGTH]);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_GOLDMONT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_GOLDMONT_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_HASH_GOLDMONT_H_
