/**
 *  @file include/stringzilla/hash/powervsx.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief IBM Power VSX backend for hash.
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_POWERVSX_H_
#define STRINGZILLA_HASH_POWERVSX_H_

#include "stringzilla/types.h"

#if STRINGZILLA_ARCH_PPC64_
#if STRINGZILLA_ARCH_PPC64_POWERVSX_

#include "stringzilla/hash/serial.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

STRINGZILLA_INLINE sz_u64_t sz_bytesum_powervsx_(sz_cptr_t text, sz_size_t length) {
    sz_u64_t sum = 0;
    __vector unsigned char const ones_u8x16 = vec_splats((unsigned char)1);

    // `vec_msum(v, ones, acc)` is the in-lane accumulator: each step adds at most 4*255 = 1020 to any
    // 32-bit lane. A lane can therefore absorb `UINT_MAX / 1020 ≈ 4.21M` iterations before it could
    // overflow. We process the input in blocks of that many 16-byte windows so the only horizontal
    // reduction (`acc[0]+acc[1]+acc[2]+acc[3]`) happens once per block — out of the hot inner loop —
    // and the inner loop carries no per-iteration counter or branch. Results stay byte-for-byte
    // identical to `sz_bytesum_serial` on multi-gigabyte inputs.
    sz_size_t const block_windows = (sz_size_t)4000000; // 4M * 1020 < UINT_MAX.
    while (length >= 16) {
        sz_size_t windows = length / 16;
        if (windows > block_windows) windows = block_windows;
        __vector unsigned int accumulator_u32x4 = vec_splats((unsigned int)0);
        for (sz_size_t window_index = 0; window_index < windows; ++window_index, text += 16) {
            __vector unsigned char bytes_u8x16 = vec_xl(0, (unsigned char const *)text);
            accumulator_u32x4 = vec_msum(bytes_u8x16, ones_u8x16,
                                         accumulator_u32x4); // Lane-wise sum of each group of 4 unsigned bytes.
        }
        sum += (sz_u64_t)accumulator_u32x4[0] + accumulator_u32x4[1] + accumulator_u32x4[2] + accumulator_u32x4[3];
        length -= windows * 16;
    }

    // Same as the scalar version for the misaligned tail.
    while (length--) sum += *(sz_u8_t const *)text++;
    return sum;
}

#if STRINGZILLA_TARGET_POWERVSX

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_bytesum_powervsx(sz_cptr_t text, sz_size_t length, sz_u64_t *checksum,
                                                sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *checksum = sz_bytesum_powervsx_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/*  StringZilla guarantees that every backend produces @b bit-identical hashes for a given input and
 *  seed. The reference is @c sz_hash_serial, built around two primitives:
 *
 *      1. `sz_emulate_aesenc_si128_serial_(state, key)` computes
 *         `MixColumns(SubBytes(ShiftRows(state))) ^ key`, one full x86-style AES encryption round.
 *      2. `sz_emulate_shuffle_epi8_serial_(state, order)` is a byte permutation in the style of
 *         @c _mm_shuffle_epi8.
 *
 *  Power8+ exposes a hardware AES round via @c __builtin_crypto_vcipher. The instruction follows
 *  the big-endian AES state mapping, which is the byte-reverse of x86's @c _mm_aesenc_si128.
 *  Empirically, as validated under QEMU against the serial reference over millions of random
 *  vectors, the exact x86-compatible round is reproduced on little-endian Power by:
 *
 *      reverse the 16 state bytes → @c vcipher with an all-zero round key → reverse back → XOR key.
 *
 *  `vcipher(s, 0)` performs `SubBytes(ShiftRows(MixColumns(...)))` over the BE-mapped state;
 *  framing it between two byte reversals realigns the rows/columns to x86's layout, after which we
 *  apply the round key XOR ourselves, so the key needs no reordering. The shuffle primitive maps
 *  directly onto `vec_perm(state, state, order)` because little-endian VSX byte indexing matches
 *  the in-memory byte order the serial code reads. On big-endian Power both byte-order assumptions
 *  break, so we delegate the whole hash family to the serial reference there. */
#pragma region AES based hashing

#if !STRINGZILLA_ARCH_BIG_ENDIAN_

/** Byte-reverse permutation selector for a 16-byte VSX register. */
STRINGZILLA_INLINE __vector unsigned char sz_aes_byte_reverse_mask_powervsx_(void) {
    __vector unsigned char const mask_u8x16 = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    return mask_u8x16;
}

/**
 *  @brief Bit-exact VSX equivalent of @c sz_emulate_aesenc_si128_serial_ using hardware AES.
 *  @return <tt>MixColumns(SubBytes(ShiftRows(state))) ^ round_key</tt>, identical to the serial reference.
 */
STRINGZILLA_INLINE sz_u128_vec_t sz_aesenc_powervsx_(sz_u128_vec_t state_vec, sz_u128_vec_t round_key_vec) {
    __vector unsigned char const rev_u8x16 = sz_aes_byte_reverse_mask_powervsx_();
    __vector unsigned char state_u8x16 = state_vec.vsx_u8;
    __vector unsigned char reversed_u8x16 = vec_perm(state_u8x16, state_u8x16, rev_u8x16);
    __vector unsigned char zero_u8x16 = vec_splats((unsigned char)0);
    // `__builtin_crypto_vcipher` is not in the AltiVec ABI, so the compilers typed it differently:
    // Clang over `vector unsigned char`, GCC over `vector unsigned long long`. The blessed
    // `vec_cipher_be` is not a substitute - its byte-order contract differs from the x86 `aesenc`
    // emulation this reversal implements.
#if defined(__clang__)
    typedef __vector unsigned char sz_vcipher_operand_t;
#else
    typedef __vector unsigned long long sz_vcipher_operand_t;
#endif
    __vector unsigned char ciphered_u8x16 = (__vector unsigned char)__builtin_crypto_vcipher(
        (sz_vcipher_operand_t)reversed_u8x16, (sz_vcipher_operand_t)zero_u8x16);
    __vector unsigned char restored_u8x16 = vec_perm(ciphered_u8x16, ciphered_u8x16, rev_u8x16);
    sz_u128_vec_t result_vec;
    result_vec.vsx_u8 = restored_u8x16;
    result_vec.u64s[0] ^= round_key_vec.u64s[0];
    result_vec.u64s[1] ^= round_key_vec.u64s[1];
    return result_vec;
}

/** Bit-exact VSX equivalent of @c sz_emulate_shuffle_epi8_serial_ via @c vec_perm. */
STRINGZILLA_INLINE sz_u128_vec_t sz_shuffle_epi8_powervsx_(sz_u128_vec_t state_vec,
                                                           sz_u8_t const order[sz_at_least_(16)]) {
    __vector unsigned char order_u8x16 = vec_xl(0, (unsigned char const *)order);
    sz_u128_vec_t result_vec;
    result_vec.vsx_u8 = vec_perm(state_vec.vsx_u8, state_vec.vsx_u8, order_u8x16);
    return result_vec;
}

#pragma region Minimal state for short inputs

STRINGZILLA_INLINE void sz_hash_state_short_update_powervsx_(sz_hash_state_aligned_for_short_t *state,
                                                             sz_u128_vec_t block_vec) {
    sz_u8_t const *shuffle = sz_hash_u8x16x4_shuffle_();
    state->aes = sz_aesenc_powervsx_(state->aes, block_vec);
    state->sum = sz_shuffle_epi8_powervsx_(state->sum, shuffle);
    state->sum.u64s[0] += block_vec.u64s[0], state->sum.u64s[1] += block_vec.u64s[1];
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_short_finalize_powervsx_(sz_hash_state_aligned_for_short_t const *state,
                                                                   sz_size_t length) {
    sz_u128_vec_t key_with_length_vec = state->key;
    key_with_length_vec.u64s[0] += length;
    sz_u128_vec_t mixed_vec = sz_aesenc_powervsx_(state->sum, state->aes);
    sz_u128_vec_t mixed_in_register_vec = sz_aesenc_powervsx_(sz_aesenc_powervsx_(mixed_vec, key_with_length_vec),
                                                              mixed_vec);
    return mixed_in_register_vec.u64s[0];
}

#pragma endregion

#pragma region Full state for long inputs

STRINGZILLA_INLINE void sz_hash_state_init_powervsx_(sz_hash_state_t *state, sz_u64_t seed) {
    __vector unsigned long long const seed_u64x2 = vec_splats((unsigned long long)seed);
    vec_xst((__vector unsigned char)seed_u64x2, 0, (unsigned char *)state->key);

    sz_u64_t const *pi_constants = sz_hash_pi_constants_();
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        __vector unsigned long long const aes_pi_u64x2 = vec_xl(
            0, (unsigned long long const *)&pi_constants[lane_index * 2]);
        __vector unsigned long long const sum_pi_u64x2 = vec_xl(
            0, (unsigned long long const *)&pi_constants[lane_index * 2 + 8]);
        vec_xst((__vector unsigned char)vec_xor(seed_u64x2, aes_pi_u64x2), 0,
                (unsigned char *)(state->aes + lane_index * 16));
        vec_xst((__vector unsigned char)vec_xor(seed_u64x2, sum_pi_u64x2), 0,
                (unsigned char *)(state->sum + lane_index * 16));
    }

    for (sz_size_t byte_index = 0; byte_index < 64; ++byte_index) state->ins[byte_index] = 0;
    state->ins_length = 0;
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_state_init_powervsx(sz_hash_state_t *state, sz_u64_t seed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_init_powervsx_(state, seed);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/** Loads the packed public state into the aligned internal twin (4x @c vec_xl
 *  per 64-byte field). */
STRINGZILLA_INLINE sz_hash_state_aligned_t sz_hash_state_load_powervsx_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state;
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_size_t const offset = lane_index * 16;
        state.aes.u128s[lane_index].vsx_u8 = vec_xl(0, (unsigned char const *)(packed->aes + offset));
        state.sum.u128s[lane_index].vsx_u8 = vec_xl(0, (unsigned char const *)(packed->sum + offset));
        state.ins.u128s[lane_index].vsx_u8 = vec_xl(0, (unsigned char const *)(packed->ins + offset));
    }
    state.key.vsx_u8 = vec_xl(0, (unsigned char const *)packed->key);
    state.ins_length = packed->ins_length;
    return state;
}

/** Stores the aligned internal twin back into the packed public state (4x @c vec_xst
 *  per 64-byte field). */
STRINGZILLA_INLINE void sz_hash_state_store_powervsx_(sz_hash_state_t *packed, sz_hash_state_aligned_t const *state) {
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        sz_size_t const offset = lane_index * 16;
        vec_xst(state->aes.u128s[lane_index].vsx_u8, 0, (unsigned char *)(packed->aes + offset));
        vec_xst(state->sum.u128s[lane_index].vsx_u8, 0, (unsigned char *)(packed->sum + offset));
        vec_xst(state->ins.u128s[lane_index].vsx_u8, 0, (unsigned char *)(packed->ins + offset));
    }
    vec_xst(state->key.vsx_u8, 0, (unsigned char *)packed->key);
    packed->ins_length = state->ins_length;
}

STRINGZILLA_INLINE void sz_hash_state_absorb_powervsx_(sz_hash_state_aligned_t *state) {
    sz_u8_t const *shuffle = sz_hash_u8x16x4_shuffle_();
    for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index) {
        state->aes.u128s[lane_index] = sz_aesenc_powervsx_(state->aes.u128s[lane_index], state->ins.u128s[lane_index]);
        state->sum.u128s[lane_index] = sz_shuffle_epi8_powervsx_(state->sum.u128s[lane_index], shuffle);
        state->sum.u128s[lane_index].u64s[0] += state->ins.u128s[lane_index].u64s[0];
        state->sum.u128s[lane_index].u64s[1] += state->ins.u128s[lane_index].u64s[1];
    }
}

STRINGZILLA_INLINE sz_u64_t sz_hash_state_finalize_powervsx_(sz_hash_state_aligned_t state) {
    sz_u8_t const *shuffle = sz_hash_u8x16x4_shuffle_();
    sz_u128_vec_t key_with_length_vec;
    key_with_length_vec.u64s[0] = state.key.u64s[0] + state.ins_length;
    key_with_length_vec.u64s[1] = state.key.u64s[1];

    // Fold the deferred final block (still buffered in `ins` - a full 64 bytes or a zero-padded tail) into each
    // lane. Folding the last block here, rather than in `update`, lets both one-shot `sz_hash` and the streaming
    // digest defer it and share this single finalization.
    sz_u128_vec_t aes0_vec = sz_aesenc_powervsx_(state.aes.u128s[0], state.ins.u128s[0]);
    sz_u128_vec_t aes1_vec = sz_aesenc_powervsx_(state.aes.u128s[1], state.ins.u128s[1]);
    sz_u128_vec_t aes2_vec = sz_aesenc_powervsx_(state.aes.u128s[2], state.ins.u128s[2]);
    sz_u128_vec_t aes3_vec = sz_aesenc_powervsx_(state.aes.u128s[3], state.ins.u128s[3]);
    sz_u128_vec_t sum0_vec = sz_shuffle_epi8_powervsx_(state.sum.u128s[0], shuffle);
    sz_u128_vec_t sum1_vec = sz_shuffle_epi8_powervsx_(state.sum.u128s[1], shuffle);
    sz_u128_vec_t sum2_vec = sz_shuffle_epi8_powervsx_(state.sum.u128s[2], shuffle);
    sz_u128_vec_t sum3_vec = sz_shuffle_epi8_powervsx_(state.sum.u128s[3], shuffle);
    sum0_vec.u64s[0] += state.ins.u128s[0].u64s[0], sum0_vec.u64s[1] += state.ins.u128s[0].u64s[1];
    sum1_vec.u64s[0] += state.ins.u128s[1].u64s[0], sum1_vec.u64s[1] += state.ins.u128s[1].u64s[1];
    sum2_vec.u64s[0] += state.ins.u128s[2].u64s[0], sum2_vec.u64s[1] += state.ins.u128s[2].u64s[1];
    sum3_vec.u64s[0] += state.ins.u128s[3].u64s[0], sum3_vec.u64s[1] += state.ins.u128s[3].u64s[1];

    sz_u128_vec_t mixed0_vec = sz_aesenc_powervsx_(sum0_vec, aes0_vec);
    sz_u128_vec_t mixed1_vec = sz_aesenc_powervsx_(sum1_vec, aes1_vec);
    sz_u128_vec_t mixed2_vec = sz_aesenc_powervsx_(sum2_vec, aes2_vec);
    sz_u128_vec_t mixed3_vec = sz_aesenc_powervsx_(sum3_vec, aes3_vec);

    sz_u128_vec_t mixed01_vec = sz_aesenc_powervsx_(mixed0_vec, mixed1_vec);
    sz_u128_vec_t mixed23_vec = sz_aesenc_powervsx_(mixed2_vec, mixed3_vec);
    sz_u128_vec_t mixed_vec = sz_aesenc_powervsx_(mixed01_vec, mixed23_vec);

    sz_u128_vec_t mixed_in_register_vec = sz_aesenc_powervsx_(sz_aesenc_powervsx_(mixed_vec, key_with_length_vec),
                                                              mixed_vec);
    return mixed_in_register_vec.u64s[0];
}

#pragma endregion

/** The @p length bytes, at most a lane, of @p text, zeros past them, from overlapping reads inside
 *  it, as a byte loop would stall on store forwarding. */
STRINGZILLA_INLINE sz_u128_vec_t sz_load_short_powervsx_(sz_cptr_t text, sz_size_t length) {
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
    lane_vec.vsx_u64 = (__vector unsigned long long) {low, high};
    return lane_vec;
}

STRINGZILLA_INLINE
STRINGZILLA_NO_STACK_PROTECTOR_ sz_u64_t sz_hash_powervsx_(sz_cptr_t start, sz_size_t length, sz_u64_t seed) {
    if (length <= 16) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_hash_state_short_update_powervsx_(&state, sz_load_short_powervsx_(start, length));
        return sz_hash_state_short_finalize_powervsx_(&state, length);
    }
    else if (length <= 32) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec;
        data0_vec.vsx_u8 = vec_xl(0, (unsigned char const *)start);
        data1_vec.vsx_u8 = vec_xl(0, (unsigned char const *)(start + length - 16));
        sz_hash_shift_in_register_serial_(&data1_vec, (int)(32 - length));
        sz_hash_state_short_update_powervsx_(&state, data0_vec);
        sz_hash_state_short_update_powervsx_(&state, data1_vec);
        return sz_hash_state_short_finalize_powervsx_(&state, length);
    }
    else if (length <= 48) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec;
        data0_vec.vsx_u8 = vec_xl(0, (unsigned char const *)start);
        data1_vec.vsx_u8 = vec_xl(0, (unsigned char const *)(start + 16));
        data2_vec.vsx_u8 = vec_xl(0, (unsigned char const *)(start + length - 16));
        sz_hash_shift_in_register_serial_(&data2_vec, (int)(48 - length));
        sz_hash_state_short_update_powervsx_(&state, data0_vec);
        sz_hash_state_short_update_powervsx_(&state, data1_vec);
        sz_hash_state_short_update_powervsx_(&state, data2_vec);
        return sz_hash_state_short_finalize_powervsx_(&state, length);
    }
    else if (length <= 64) {
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_serial_(&state, seed);
        sz_u128_vec_t data0_vec, data1_vec, data2_vec, data3_vec;
        data0_vec.vsx_u8 = vec_xl(0, (unsigned char const *)start);
        data1_vec.vsx_u8 = vec_xl(0, (unsigned char const *)(start + 16));
        data2_vec.vsx_u8 = vec_xl(0, (unsigned char const *)(start + 32));
        data3_vec.vsx_u8 = vec_xl(0, (unsigned char const *)(start + length - 16));
        sz_hash_shift_in_register_serial_(&data3_vec, (int)(64 - length));
        sz_hash_state_short_update_powervsx_(&state, data0_vec);
        sz_hash_state_short_update_powervsx_(&state, data1_vec);
        sz_hash_state_short_update_powervsx_(&state, data2_vec);
        sz_hash_state_short_update_powervsx_(&state, data3_vec);
        return sz_hash_state_short_finalize_powervsx_(&state, length);
    }
    else {
        // The aligned twin lets the kernels use clean aligned lane access; one-shot never touches the packed type
        // except to reuse `init` (layout-locked by the `static_assert`s on `sz_hash_state_aligned_t`).
        sz_align_(64) sz_hash_state_aligned_t state;
        sz_hash_state_init_powervsx_((sz_hash_state_t *)&state, seed);

        // Absorb every full 64-byte block except the last; the final block (a full 64 or a partial
        // tail) stays buffered in `ins` for `sz_hash_state_finalize_powervsx_` to fold - the same
        // deferral the streaming path uses.
        for (; state.ins_length + 64 < length; state.ins_length += 64) {
            for (sz_size_t lane_index = 0; lane_index < 4; ++lane_index)
                state.ins.u128s[lane_index].vsx_u8 = vec_xl(
                    0, (unsigned char const *)(start + state.ins_length + lane_index * 16));
            sz_hash_state_absorb_powervsx_(&state);
        }

        // Stage the final [ins_length, length) bytes (1..64) into a zeroed buffer; finalize folds them.
        for (sz_size_t byte_index = 0; byte_index != 64; ++byte_index) state.ins.u8s[byte_index] = 0;
        for (sz_size_t byte_index = 0; state.ins_length < length; ++byte_index, ++state.ins_length)
            state.ins.u8s[byte_index] = (sz_u8_t)start[state.ins_length];
        return sz_hash_state_finalize_powervsx_(state);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API STRINGZILLA_NO_STACK_PROTECTOR_ sz_status_t sz_hash_powervsx(sz_cptr_t start, sz_size_t length,
                                                                             sz_u64_t seed, sz_u64_t *hash,
                                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_powervsx_(start, length, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_strings_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_u64_t seed, sz_u64_t *hashes,
                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Views arrive 64 at a time, as an accessor costs one indirect call per batch.
    sz_string_view_t views[64];
    for (sz_size_t row = 0; row != count; ++row) {
        if (row % 64 == 0 && order)
            sz_strings_get_(strings, order + row, sz_min_of_two(count - row, (sz_size_t)64), views);
        if (row % 64 == 0 && !order) sz_strings_get_block_(strings, row, views);
        hashes[row] = sz_hash_powervsx_(views[row % 64].start, views[row % 64].length, seed);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_multiseed_powervsx(sz_cptr_t text, sz_size_t length,             //
                                                       sz_u64_t const *seeds, sz_size_t seeds_count, //
                                                       sz_u64_t *hashes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Long inputs share no normalization to amortize, and each runs four independent AES lanes.
    if (length > 64 || seeds_count < 2) {
        for (sz_size_t seed_index = 0; seed_index < seeds_count; ++seed_index)
            hashes[seed_index] = sz_hash_powervsx_(text, length, seeds[seed_index]);
        return sz_success_k;
    }

    // An x86 `aesenc` is a byte-reversed `vcipher`, and the round key XOR commutes with the
    // reversal, so the AES chains live in the reversed domain: every round is one `vcipher`
    // keyed by a text-lane reversed once up front.
    __vector unsigned char const reverse_u8x16 = sz_aes_byte_reverse_mask_powervsx_();
    __vector unsigned char const shuffle_u8x16 = vec_xl(0, (unsigned char const *)sz_hash_u8x16x4_shuffle_());
    sz_u64_t const *pi_constants = sz_hash_pi_constants_();
    __vector unsigned long long const aes_pi_u64x2 = vec_xl(0, (unsigned long long const *)&pi_constants[0]);
    __vector unsigned long long const sum_pi_u64x2 = vec_xl(0, (unsigned long long const *)&pi_constants[8]);
    __vector unsigned long long const length_u64x2 = {(unsigned long long)length, 0};

    // Empty inputs still absorb a single zero lane, and the last partial lane is zero-padded.
    __vector unsigned long long text_lanes_u64x2[4];
    __vector unsigned char reversed_lanes_u8x16[4];
    sz_size_t const text_lanes_count = length <= 16 ? 1 : sz_size_divide_round_up(length, 16);
    for (sz_size_t lane_index = 0; lane_index != text_lanes_count; ++lane_index) {
        sz_size_t const lane_offset = lane_index * 16;
        sz_size_t const lane_length = sz_min_of_two(length - lane_offset, (sz_size_t)16);
        __vector unsigned char const lane_u8x16 = sz_load_short_powervsx_(text + lane_offset, lane_length).vsx_u8;
        text_lanes_u64x2[lane_index] = (__vector unsigned long long)lane_u8x16;
        reversed_lanes_u8x16[lane_index] = vec_perm(lane_u8x16, lane_u8x16, reverse_u8x16);
    }

    // Four seeds per pass keep four `vcipher` chains in flight; a short last pass repeats a seed.
    sz_size_t const last_seed_index = seeds_count - 1;
    for (sz_size_t seed_index = 0; seed_index < seeds_count; seed_index += 4) {
        sz_u64_t const seed0 = seeds[seed_index];
        sz_u64_t const seed1 = seeds[sz_min_of_two(seed_index + 1, last_seed_index)];
        sz_u64_t const seed2 = seeds[sz_min_of_two(seed_index + 2, last_seed_index)];
        sz_u64_t const seed3 = seeds[sz_min_of_two(seed_index + 3, last_seed_index)];
        __vector unsigned long long const seed0_u64x2 = vec_splats((unsigned long long)seed0);
        __vector unsigned long long const seed1_u64x2 = vec_splats((unsigned long long)seed1);
        __vector unsigned long long const seed2_u64x2 = vec_splats((unsigned long long)seed2);
        __vector unsigned long long const seed3_u64x2 = vec_splats((unsigned long long)seed3);
        __vector unsigned char aes0_u8x16 = (__vector unsigned char)vec_xor(seed0_u64x2, aes_pi_u64x2);
        __vector unsigned char aes1_u8x16 = (__vector unsigned char)vec_xor(seed1_u64x2, aes_pi_u64x2);
        __vector unsigned char aes2_u8x16 = (__vector unsigned char)vec_xor(seed2_u64x2, aes_pi_u64x2);
        __vector unsigned char aes3_u8x16 = (__vector unsigned char)vec_xor(seed3_u64x2, aes_pi_u64x2);
        aes0_u8x16 = vec_perm(aes0_u8x16, aes0_u8x16, reverse_u8x16);
        aes1_u8x16 = vec_perm(aes1_u8x16, aes1_u8x16, reverse_u8x16);
        aes2_u8x16 = vec_perm(aes2_u8x16, aes2_u8x16, reverse_u8x16);
        aes3_u8x16 = vec_perm(aes3_u8x16, aes3_u8x16, reverse_u8x16);
        __vector unsigned long long sum0_u64x2 = vec_xor(seed0_u64x2, sum_pi_u64x2);
        __vector unsigned long long sum1_u64x2 = vec_xor(seed1_u64x2, sum_pi_u64x2);
        __vector unsigned long long sum2_u64x2 = vec_xor(seed2_u64x2, sum_pi_u64x2);
        __vector unsigned long long sum3_u64x2 = vec_xor(seed3_u64x2, sum_pi_u64x2);

        for (sz_size_t lane_index = 0; lane_index != text_lanes_count; ++lane_index) {
            __vector unsigned char const reversed_lane_u8x16 = reversed_lanes_u8x16[lane_index];
            __vector unsigned long long const text_lane_u64x2 = text_lanes_u64x2[lane_index];
            aes0_u8x16 = vec_cipher_be(aes0_u8x16, reversed_lane_u8x16);
            aes1_u8x16 = vec_cipher_be(aes1_u8x16, reversed_lane_u8x16);
            aes2_u8x16 = vec_cipher_be(aes2_u8x16, reversed_lane_u8x16);
            aes3_u8x16 = vec_cipher_be(aes3_u8x16, reversed_lane_u8x16);
            sum0_u64x2 = vec_add(
                (__vector unsigned long long)vec_perm((__vector unsigned char)sum0_u64x2,
                                                      (__vector unsigned char)sum0_u64x2, shuffle_u8x16),
                text_lane_u64x2);
            sum1_u64x2 = vec_add(
                (__vector unsigned long long)vec_perm((__vector unsigned char)sum1_u64x2,
                                                      (__vector unsigned char)sum1_u64x2, shuffle_u8x16),
                text_lane_u64x2);
            sum2_u64x2 = vec_add(
                (__vector unsigned long long)vec_perm((__vector unsigned char)sum2_u64x2,
                                                      (__vector unsigned char)sum2_u64x2, shuffle_u8x16),
                text_lane_u64x2);
            sum3_u64x2 = vec_add(
                (__vector unsigned long long)vec_perm((__vector unsigned char)sum3_u64x2,
                                                      (__vector unsigned char)sum3_u64x2, shuffle_u8x16),
                text_lane_u64x2);
        }

        // Finalization is `aesenc(aesenc(mixed, key + length), mixed)` over
        // `mixed = aesenc(sum, aes)`, once the sum and the length-salted key are reversed
        // into the AES domain.
        __vector unsigned char const key0_u8x16 = (__vector unsigned char)vec_add(seed0_u64x2, length_u64x2);
        __vector unsigned char const key1_u8x16 = (__vector unsigned char)vec_add(seed1_u64x2, length_u64x2);
        __vector unsigned char const key2_u8x16 = (__vector unsigned char)vec_add(seed2_u64x2, length_u64x2);
        __vector unsigned char const key3_u8x16 = (__vector unsigned char)vec_add(seed3_u64x2, length_u64x2);
        __vector unsigned char const mixed0_u8x16 = vec_cipher_be(
            vec_perm((__vector unsigned char)sum0_u64x2, (__vector unsigned char)sum0_u64x2, reverse_u8x16),
            aes0_u8x16);
        __vector unsigned char const mixed1_u8x16 = vec_cipher_be(
            vec_perm((__vector unsigned char)sum1_u64x2, (__vector unsigned char)sum1_u64x2, reverse_u8x16),
            aes1_u8x16);
        __vector unsigned char const mixed2_u8x16 = vec_cipher_be(
            vec_perm((__vector unsigned char)sum2_u64x2, (__vector unsigned char)sum2_u64x2, reverse_u8x16),
            aes2_u8x16);
        __vector unsigned char const mixed3_u8x16 = vec_cipher_be(
            vec_perm((__vector unsigned char)sum3_u64x2, (__vector unsigned char)sum3_u64x2, reverse_u8x16),
            aes3_u8x16);
        __vector unsigned char const keyed0_u8x16 = vec_cipher_be(mixed0_u8x16,
                                                                  vec_perm(key0_u8x16, key0_u8x16, reverse_u8x16));
        __vector unsigned char const keyed1_u8x16 = vec_cipher_be(mixed1_u8x16,
                                                                  vec_perm(key1_u8x16, key1_u8x16, reverse_u8x16));
        __vector unsigned char const keyed2_u8x16 = vec_cipher_be(mixed2_u8x16,
                                                                  vec_perm(key2_u8x16, key2_u8x16, reverse_u8x16));
        __vector unsigned char const keyed3_u8x16 = vec_cipher_be(mixed3_u8x16,
                                                                  vec_perm(key3_u8x16, key3_u8x16, reverse_u8x16));
        __vector unsigned char const folded0_u8x16 = vec_cipher_be(keyed0_u8x16, mixed0_u8x16);
        __vector unsigned char const folded1_u8x16 = vec_cipher_be(keyed1_u8x16, mixed1_u8x16);
        __vector unsigned char const folded2_u8x16 = vec_cipher_be(keyed2_u8x16, mixed2_u8x16);
        __vector unsigned char const folded3_u8x16 = vec_cipher_be(keyed3_u8x16, mixed3_u8x16);
        __vector unsigned long long const hash0_u64x2 = (__vector unsigned long long)vec_perm(
            folded0_u8x16, folded0_u8x16, reverse_u8x16);
        __vector unsigned long long const hash1_u64x2 = (__vector unsigned long long)vec_perm(
            folded1_u8x16, folded1_u8x16, reverse_u8x16);
        __vector unsigned long long const hash2_u64x2 = (__vector unsigned long long)vec_perm(
            folded2_u8x16, folded2_u8x16, reverse_u8x16);
        __vector unsigned long long const hash3_u64x2 = (__vector unsigned long long)vec_perm(
            folded3_u8x16, folded3_u8x16, reverse_u8x16);
        hashes[seed_index] = hash0_u64x2[0];
        if (seed_index + 1 < seeds_count) hashes[seed_index + 1] = hash1_u64x2[0];
        if (seed_index + 2 < seeds_count) hashes[seed_index + 2] = hash2_u64x2[0];
        if (seed_index + 3 < seeds_count) hashes[seed_index + 3] = hash3_u64x2[0];
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_update_powervsx(sz_hash_state_t *packed, sz_cptr_t text, sz_size_t length,
                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Load the packed public state (any alignment) into an aligned twin once, buffer/absorb on it, then store back.
    sz_hash_state_aligned_t state = sz_hash_state_load_powervsx_(packed);
    while (length) {
        sz_size_t progress_in_block = state.ins_length % 64;
        // A full block from an earlier fill is still buffered: its absorption is deferred so
        // `digest` can choose the same minimal (<=64) / full (>64) path the one-shot `sz_hash`
        // would, keyed on the total length. Now that more bytes have arrived, that block is
        // interior - flush it and clear the buffer.
        if (progress_in_block == 0 && state.ins_length != 0) {
            sz_hash_state_absorb_powervsx_(&state);
            for (sz_size_t byte_index = 0; byte_index < 64; ++byte_index) state.ins.u8s[byte_index] = 0;
        }
        sz_size_t to_copy = sz_min_of_two(length, 64 - progress_in_block);
        state.ins_length += to_copy;
        length -= to_copy;
        // Append to the internal buffer; the block that exactly fills it stays deferred (see above).
        while (to_copy--) state.ins.u8s[progress_in_block++] = (sz_u8_t)*text++;
    }
    sz_hash_state_store_powervsx_(packed, &state);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE sz_u64_t sz_hash_state_digest_powervsx_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state = sz_hash_state_load_powervsx_(packed);
    sz_size_t length = state.ins_length;
    // Inputs longer than one block fold through the full four-lane state. The deferred final block is still
    // buffered in `ins`, and `sz_hash_state_finalize_powervsx_` folds it - reproducing one-shot `sz_hash` exactly.
    if (length > 64) return sz_hash_state_finalize_powervsx_(state);

    // Switch back to a smaller "short" state for small inputs; the aligned twin lanes are read directly.
    sz_hash_state_aligned_for_short_t minimal_state;
    minimal_state.key = state.key;
    minimal_state.aes = state.aes.u128s[0];
    minimal_state.sum = state.sum.u128s[0];
    if (length <= 16) {
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[0]);
        return sz_hash_state_short_finalize_powervsx_(&minimal_state, length);
    }
    else if (length <= 32) {
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[1]);
        return sz_hash_state_short_finalize_powervsx_(&minimal_state, length);
    }
    else if (length <= 48) {
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[2]);
        return sz_hash_state_short_finalize_powervsx_(&minimal_state, length);
    }
    else {
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[0]);
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[1]);
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[2]);
        sz_hash_state_short_update_powervsx_(&minimal_state, state.ins.u128s[3]);
        return sz_hash_state_short_finalize_powervsx_(&minimal_state, length);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_state_digest_powervsx(sz_hash_state_t const *packed, sz_u64_t *hash,
                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_state_digest_powervsx_(packed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_fill_random_powervsx(sz_ptr_t target, sz_size_t length, sz_u64_t nonce,
                                                    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u64_t const *pi_constants = sz_hash_pi_constants_();
    sz_u128_vec_t input_vec, pi_vec, key_vec, generated_vec;
    for (sz_size_t lane_index = 0; length; ++lane_index) {
        input_vec.u64s[0] = input_vec.u64s[1] = nonce + lane_index;
        pi_vec = ((sz_u128_vec_t const *)pi_constants)[lane_index % 4];
        key_vec.u64s[0] = nonce ^ pi_vec.u64s[0];
        key_vec.u64s[1] = nonce ^ pi_vec.u64s[1];
        generated_vec = sz_aesenc_powervsx_(input_vec, key_vec);
        for (sz_size_t byte_index = 0; byte_index < 16 && length; ++byte_index, --length)
            *target++ = generated_vec.u8s[byte_index];
    }
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#else // STRINGZILLA_ARCH_BIG_ENDIAN_

/*  On big-endian Power, the hardware AES byte mapping and the @c vec_perm shuffle indexing both
 *  diverge from the x86 layout of the serial reference, so we delegate to keep hashes bit-exact. */

#if STRINGZILLA_FAMILY_HASH
/** Big-endian Power stub: delegates to @c sz_hash_serial to preserve bit-exact digests. */
STRINGZILLA_API sz_status_t sz_hash_powervsx(sz_cptr_t start, sz_size_t length, sz_u64_t seed, sz_u64_t *hash,
                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_serial_(start, length, seed);
    return sz_success_k;
}

/** Big-endian Power stub: delegates to @c sz_hash_strings_serial. */
STRINGZILLA_API sz_status_t sz_hash_strings_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_u64_t seed, sz_u64_t *hashes,
                                                     sz_stream_t stream) {
    return sz_hash_strings_serial(strings, order, count, seed, hashes, stream);
}

/** Big-endian Power stub: delegates to @c sz_hash_multiseed_serial. */
STRINGZILLA_API sz_status_t sz_hash_multiseed_powervsx(sz_cptr_t text, sz_size_t length,             //
                                                       sz_u64_t const *seeds, sz_size_t seeds_count, //
                                                       sz_u64_t *hashes, sz_stream_t stream) {
    return sz_hash_multiseed_serial(text, length, seeds, seeds_count, hashes, stream);
}

/** Big-endian Power stub: delegates to @c sz_hash_state_init_serial. */
STRINGZILLA_API sz_status_t sz_hash_state_init_powervsx(sz_hash_state_t *state, sz_u64_t seed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_init_serial_(state, seed);
    return sz_success_k;
}

/** Big-endian Power stub: delegates to @c sz_hash_state_update_serial. */
STRINGZILLA_API sz_status_t sz_hash_state_update_powervsx(sz_hash_state_t *state, sz_cptr_t text, sz_size_t length,
                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_update_serial_(state, text, length);
    return sz_success_k;
}

/** Big-endian Power stub: delegates to @c sz_hash_state_digest_serial. */
STRINGZILLA_API sz_status_t sz_hash_state_digest_powervsx(sz_hash_state_t const *state, sz_u64_t *hash,
                                                          sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_state_digest_serial_(state);
    return sz_success_k;
}

/** Big-endian Power stub: delegates to @c sz_fill_random_serial. */
STRINGZILLA_API sz_status_t sz_fill_random_powervsx(sz_ptr_t target, sz_size_t length, sz_u64_t nonce,
                                                    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_fill_random_serial_(target, length, nonce);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_ARCH_BIG_ENDIAN_

#pragma endregion AES based hashing

/*  POWER8 added @c vshasigmaw, which computes all four SHA-256 sigma functions over every lane at
 *  once, but no round instruction. Each working variable therefore lives splatted across its own
 *  register, so the rounds need no lane bookkeeping, and the schedule grows four words at once. */
#pragma region SHA256

/** Loads four big-endian SHA-256 message words, byte-swapping each on little-endian Power. */
STRINGZILLA_INLINE __vector unsigned int sz_sha256_load_words_powervsx_(sz_u8_t const *bytes) {
    __vector unsigned int words_u32x4 = (__vector unsigned int)vec_xl(0, (unsigned char const *)bytes);
#if !STRINGZILLA_ARCH_BIG_ENDIAN_
    words_u32x4 = vec_revb(words_u32x4);
#endif
    return words_u32x4;
}

/** Runs one SHA-256 round over splatted working variables, updating @p d_u32x4 and @p h_u32x4. */
STRINGZILLA_INLINE void sz_sha256_round_powervsx_(                                                //
    __vector unsigned int a_u32x4, __vector unsigned int b_u32x4, __vector unsigned int c_u32x4,  //
    __vector unsigned int *d_u32x4, __vector unsigned int e_u32x4, __vector unsigned int f_u32x4, //
    __vector unsigned int g_u32x4, __vector unsigned int *h_u32x4, __vector unsigned int word_u32x4) {
    __vector unsigned int const choice_u32x4 = vec_sel(g_u32x4, f_u32x4, e_u32x4);
    // Where `a` and `b` differ, `c` breaks the tie; elsewhere they agree.
    __vector unsigned int const majority_u32x4 = vec_sel(b_u32x4, c_u32x4, vec_xor(a_u32x4, b_u32x4));
    __vector unsigned int const first_u32x4 = vec_add(vec_add(*h_u32x4, word_u32x4),
                                                      vec_add(vec_shasigma_be(e_u32x4, 1, 0xF), choice_u32x4));
    __vector unsigned int const second_u32x4 = vec_add(vec_shasigma_be(a_u32x4, 1, 0), majority_u32x4);
    *d_u32x4 = vec_add(*d_u32x4, first_u32x4);
    *h_u32x4 = vec_add(first_u32x4, second_u32x4);
}

/** Runs four SHA-256 rounds over the next four schedule words, summed with round constants. */
STRINGZILLA_INLINE void sz_sha256_quad_round_powervsx_(                                             //
    __vector unsigned int *a_u32x4, __vector unsigned int *b_u32x4, __vector unsigned int *c_u32x4, //
    __vector unsigned int *d_u32x4, __vector unsigned int *e_u32x4, __vector unsigned int *f_u32x4, //
    __vector unsigned int *g_u32x4, __vector unsigned int *h_u32x4, __vector unsigned int words_u32x4) {
    sz_sha256_round_powervsx_(*a_u32x4, *b_u32x4, *c_u32x4, d_u32x4, *e_u32x4, *f_u32x4, *g_u32x4, h_u32x4,
                              vec_splat(words_u32x4, 0));
    sz_sha256_round_powervsx_(*h_u32x4, *a_u32x4, *b_u32x4, c_u32x4, *d_u32x4, *e_u32x4, *f_u32x4, g_u32x4,
                              vec_splat(words_u32x4, 1));
    sz_sha256_round_powervsx_(*g_u32x4, *h_u32x4, *a_u32x4, b_u32x4, *c_u32x4, *d_u32x4, *e_u32x4, f_u32x4,
                              vec_splat(words_u32x4, 2));
    sz_sha256_round_powervsx_(*f_u32x4, *g_u32x4, *h_u32x4, a_u32x4, *b_u32x4, *c_u32x4, *d_u32x4, e_u32x4,
                              vec_splat(words_u32x4, 3));
}

/** Derives the next four message schedule words from the previous sixteen, oldest quarter first. */
STRINGZILLA_INLINE __vector unsigned int sz_sha256_extend_powervsx_(                  //
    __vector unsigned int oldest_words_u32x4, __vector unsigned int next_words_u32x4, //
    __vector unsigned int ninth_words_u32x4, __vector unsigned int newest_words_u32x4) {
    __vector unsigned char const second_to_fifth_u8x16 = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    __vector unsigned char const upper_half_down_u8x16 = {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
    __vector unsigned char const lower_half_up_u8x16 = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
    __vector unsigned int const zeros_u32x4 = vec_splats((unsigned int)0);
    __vector unsigned int const fifteenth_words_u32x4 = vec_perm(oldest_words_u32x4, next_words_u32x4,
                                                                 second_to_fifth_u8x16);
    __vector unsigned int const seventh_words_u32x4 = vec_perm(ninth_words_u32x4, newest_words_u32x4,
                                                               second_to_fifth_u8x16);
    __vector unsigned int words_u32x4 = vec_add(vec_add(oldest_words_u32x4, seventh_words_u32x4),
                                                vec_shasigma_be(fifteenth_words_u32x4, 0, 0));
    // The first two words take `sigma1` of the two newest ones, the last two of the two just made.
    words_u32x4 = vec_add(words_u32x4,
                          vec_perm(vec_shasigma_be(newest_words_u32x4, 0, 0xF), zeros_u32x4, upper_half_down_u8x16));
    words_u32x4 = vec_add(words_u32x4,
                          vec_perm(zeros_u32x4, vec_shasigma_be(words_u32x4, 0, 0xF), lower_half_up_u8x16));
    return words_u32x4;
}

/**
 *  @brief Processes a single 512-bit (64-byte) block using SHA256 with the POWER8 @c vshasigmaw.
 *  @param[in,out] hash Pointer to 8x 32-bit hash values, modified in place.
 *  @param[in] block Pointer to 64-byte message block.
 */
STRINGZILLA_INLINE void sz_sha256_process_block_powervsx_(
    sz_u32_t hash[sz_at_least_(8)], sz_u8_t const block[sz_at_least_(STRINGZILLA_SHA256_BLOCK_LENGTH)]) {
    sz_u32_t const *round_constants = sz_sha256_round_constants_();
    __vector unsigned int const abcd_saved_u32x4 = vec_xl(0, &hash[0]);
    __vector unsigned int const efgh_saved_u32x4 = vec_xl(0, &hash[4]);
    __vector unsigned int a_u32x4 = vec_splat(abcd_saved_u32x4, 0), b_u32x4 = vec_splat(abcd_saved_u32x4, 1);
    __vector unsigned int c_u32x4 = vec_splat(abcd_saved_u32x4, 2), d_u32x4 = vec_splat(abcd_saved_u32x4, 3);
    __vector unsigned int e_u32x4 = vec_splat(efgh_saved_u32x4, 0), f_u32x4 = vec_splat(efgh_saved_u32x4, 1);
    __vector unsigned int g_u32x4 = vec_splat(efgh_saved_u32x4, 2), h_u32x4 = vec_splat(efgh_saved_u32x4, 3);

    __vector unsigned int schedule0_u32x4 = sz_sha256_load_words_powervsx_(block + 0);
    __vector unsigned int schedule1_u32x4 = sz_sha256_load_words_powervsx_(block + 16);
    __vector unsigned int schedule2_u32x4 = sz_sha256_load_words_powervsx_(block + 32);
    __vector unsigned int schedule3_u32x4 = sz_sha256_load_words_powervsx_(block + 48);

    // Rounds 0-15, straight from the block; every four rounds the roles of `a..d` and `e..h` swap.
    sz_sha256_quad_round_powervsx_(&a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4, &e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4,
                                   vec_add(schedule0_u32x4, vec_xl(0, round_constants + 0)));
    sz_sha256_quad_round_powervsx_(&e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4, &a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4,
                                   vec_add(schedule1_u32x4, vec_xl(0, round_constants + 4)));
    sz_sha256_quad_round_powervsx_(&a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4, &e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4,
                                   vec_add(schedule2_u32x4, vec_xl(0, round_constants + 8)));
    sz_sha256_quad_round_powervsx_(&e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4, &a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4,
                                   vec_add(schedule3_u32x4, vec_xl(0, round_constants + 12)));

    // Rounds 16-63, sixteen per turn, so each turn starts with the roles where the first one did.
    for (sz_size_t turn_index = 1; turn_index != 4; ++turn_index) {
        sz_u32_t const *turn_constants = round_constants + turn_index * 16;
        schedule0_u32x4 = sz_sha256_extend_powervsx_(schedule0_u32x4, schedule1_u32x4, schedule2_u32x4,
                                                     schedule3_u32x4);
        sz_sha256_quad_round_powervsx_(&a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4, &e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4,
                                       vec_add(schedule0_u32x4, vec_xl(0, turn_constants + 0)));
        schedule1_u32x4 = sz_sha256_extend_powervsx_(schedule1_u32x4, schedule2_u32x4, schedule3_u32x4,
                                                     schedule0_u32x4);
        sz_sha256_quad_round_powervsx_(&e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4, &a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4,
                                       vec_add(schedule1_u32x4, vec_xl(0, turn_constants + 4)));
        schedule2_u32x4 = sz_sha256_extend_powervsx_(schedule2_u32x4, schedule3_u32x4, schedule0_u32x4,
                                                     schedule1_u32x4);
        sz_sha256_quad_round_powervsx_(&a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4, &e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4,
                                       vec_add(schedule2_u32x4, vec_xl(0, turn_constants + 8)));
        schedule3_u32x4 = sz_sha256_extend_powervsx_(schedule3_u32x4, schedule0_u32x4, schedule1_u32x4,
                                                     schedule2_u32x4);
        sz_sha256_quad_round_powervsx_(&e_u32x4, &f_u32x4, &g_u32x4, &h_u32x4, &a_u32x4, &b_u32x4, &c_u32x4, &d_u32x4,
                                       vec_add(schedule3_u32x4, vec_xl(0, turn_constants + 12)));
    }

    // Gather the splatted variables back into `abcd` and `efgh`, then add the compressed chunk.
    __vector unsigned int const abcd_u32x4 = (__vector unsigned int)vec_mergeh(
        (__vector unsigned long long)vec_mergeh(a_u32x4, b_u32x4),
        (__vector unsigned long long)vec_mergeh(c_u32x4, d_u32x4));
    __vector unsigned int const efgh_u32x4 = (__vector unsigned int)vec_mergeh(
        (__vector unsigned long long)vec_mergeh(e_u32x4, f_u32x4),
        (__vector unsigned long long)vec_mergeh(g_u32x4, h_u32x4));
    vec_xst(vec_add(abcd_u32x4, abcd_saved_u32x4), 0, &hash[0]);
    vec_xst(vec_add(efgh_u32x4, efgh_saved_u32x4), 0, &hash[4]);
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_sha256_state_init_powervsx(sz_sha256_state_t *state, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_u32_t const *initial_hash = sz_sha256_initial_hash_();
    vec_xst(vec_xl(0, &initial_hash[0]), 0, &state->hash[0]);
    vec_xst(vec_xl(0, &initial_hash[4]), 0, &state->hash[4]);
    state->block_length = 0, state->total_length = 0;
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE void sz_sha256_state_update_powervsx_(sz_sha256_state_t *state, sz_cptr_t data, sz_size_t length) {
    sz_u8_t const *input = (sz_u8_t const *)data;
    sz_size_t const current_block_index = state->block_length / STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const final_block_index = (state->block_length + length) / STRINGZILLA_SHA256_BLOCK_LENGTH;
    int const stays_in_the_block = current_block_index == final_block_index;
    int const fills_the_block = (state->block_length + length) % STRINGZILLA_SHA256_BLOCK_LENGTH == 0;

    state->total_length += length;

    // Fast path: stays in same block and doesn't fill it
    if (stays_in_the_block && !fills_the_block) {
        for (; length; --length, ++state->block_length, ++input) state->block[state->block_length] = *input;
        return;
    }

    // Calculate head, body, and tail lengths
    sz_size_t const head_length = (STRINGZILLA_SHA256_BLOCK_LENGTH - state->block_length) %
                                  STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const tail_length = (state->block_length + length) % STRINGZILLA_SHA256_BLOCK_LENGTH;
    sz_size_t const body_length = length - head_length - tail_length;

    // Copy hash to aligned local buffer
    sz_align_(16) sz_u32_t hash[8];
    vec_xst(vec_xl(0, &state->hash[0]), 0, &hash[0]);
    vec_xst(vec_xl(0, &state->hash[4]), 0, &hash[4]);

    // Process head to complete the current block
    if (head_length) {
        for (sz_size_t byte_index = 0; byte_index < head_length; ++byte_index)
            state->block[state->block_length++] = input[byte_index];
        sz_sha256_process_block_powervsx_(hash, state->block);
        state->block_length = 0;
        input += head_length;
    }

    // Process body (complete aligned blocks)
    for (sz_size_t processed = 0; processed < body_length;
         processed += STRINGZILLA_SHA256_BLOCK_LENGTH, input += STRINGZILLA_SHA256_BLOCK_LENGTH)
        sz_sha256_process_block_powervsx_(hash, input);

    // Process tail (remaining bytes into block buffer)
    for (sz_size_t byte_index = 0; byte_index < tail_length; ++byte_index) state->block[byte_index] = input[byte_index];
    state->block_length = (sz_u8_t)tail_length;

    // Copy hash back
    vec_xst(vec_xl(0, &hash[0]), 0, &state->hash[0]);
    vec_xst(vec_xl(0, &hash[4]), 0, &state->hash[4]);
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_sha256_state_update_powervsx(sz_sha256_state_t *state, sz_cptr_t text, sz_size_t length,
                                                            sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_update_powervsx_(state, text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE void sz_sha256_state_digest_powervsx_(
    sz_sha256_state_t const *state_ptr, sz_u8_t digest[sz_at_least_(STRINGZILLA_SHA256_DIGEST_LENGTH)]) {
    // Create a copy of the state for padding
    sz_sha256_state_t state = *state_ptr;
    __vector unsigned char const zeros_u8x16 = vec_splats((unsigned char)0);

    // Append the '1' bit (0x80 byte) after the message
    state.block[state.block_length++] = 0x80;

    // If there's not enough room for the 64-bit length, pad this block and process it
    if (state.block_length > 56) {
        sz_size_t remaining = STRINGZILLA_SHA256_BLOCK_LENGTH - state.block_length;
        sz_size_t vector_bytes = (remaining / 16) * 16;
        for (sz_size_t byte_index = 0; byte_index < vector_bytes; byte_index += 16)
            vec_xst(zeros_u8x16, 0, &state.block[state.block_length + byte_index]);
        for (sz_size_t byte_index = vector_bytes; byte_index < remaining; ++byte_index)
            state.block[state.block_length + byte_index] = 0;
        sz_sha256_process_block_powervsx_(state.hash, state.block);
        state.block_length = 0;
    }

    // Pad with zeros until we have 56 bytes
    sz_size_t remaining = 56 - state.block_length;
    sz_size_t vector_bytes = (remaining / 16) * 16;
    for (sz_size_t byte_index = 0; byte_index < vector_bytes; byte_index += 16)
        vec_xst(zeros_u8x16, 0, &state.block[state.block_length + byte_index]);
    for (sz_size_t byte_index = vector_bytes; byte_index < remaining; ++byte_index)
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
    sz_sha256_process_block_powervsx_(state.hash, state.block);

    // Produce the final hash digest in big-endian format
    for (sz_size_t lane_index = 0; lane_index < 8; ++lane_index) {
        digest[lane_index * 4 + 0] = (sz_u8_t)(state.hash[lane_index] >> 24);
        digest[lane_index * 4 + 1] = (sz_u8_t)(state.hash[lane_index] >> 16);
        digest[lane_index * 4 + 2] = (sz_u8_t)(state.hash[lane_index] >> 8);
        digest[lane_index * 4 + 3] = (sz_u8_t)(state.hash[lane_index] >> 0);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_sha256_state_digest_powervsx(
    sz_sha256_state_t const *state, sz_u8_t digest[sz_at_least_(STRINGZILLA_SHA256_DIGEST_LENGTH)],
    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_sha256_state_digest_powervsx_(state, digest);
    return sz_success_k;
}

/*  Each round waits on the one before it, so lanes share no work; the batched kernels walk the
 *  states one by one, reaching the vector compressor instead of the serial one. */

STRINGZILLA_API sz_status_t sz_sha256_multistate_update_powervsx(sz_sha256_state_t *states,
                                                                 sz_strings_view_t const *texts, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_string_view_t views[64];
    for (sz_size_t block_start = 0; block_start < texts->count; block_start += 64) {
        sz_size_t const block_count = sz_strings_get_block_(texts, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position)
            sz_sha256_state_update_powervsx_(&states[block_start + position], views[position].start,
                                             views[position].length);
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_digest_powervsx(sz_sha256_state_t const *states,
                                                                 sz_size_t states_count, sz_u8_t *digests,
                                                                 sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    for (sz_size_t lane_index = 0; lane_index != states_count; ++lane_index)
        sz_sha256_state_digest_powervsx_(&states[lane_index], &digests[lane_index * STRINGZILLA_SHA256_DIGEST_LENGTH]);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#pragma endregion SHA256

#endif // STRINGZILLA_TARGET_POWERVSX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_PPC64_POWERVSX_
#endif // STRINGZILLA_ARCH_PPC64_

#endif // STRINGZILLA_HASH_POWERVSX_H_
