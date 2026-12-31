/**
 *  @file include/stringzilla/cipher/rvvcrypto.h
 *  @author Ash Vardanian
 *  @date August 4, 2026
 *  @brief RISC-V vector-crypto backend for AES-256 in counter and Galois/counter modes.
 *
 *  Two vector-crypto extensions carry this backend.
 *
 *  @sa c/stringzilla/cipher.h
 */
#ifndef STRINGZILLA_CIPHER_RVVCRYPTO_H_
#define STRINGZILLA_CIPHER_RVVCRYPTO_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_RISCV64_
#if STRINGZILLA_ARCH_RISCV64_RVVCRYPTO_

#include "stringzilla/cipher/serial.h" // `sz_aes256_gcm_decrypting_k`, `sz_aes256_gcm_direction_t`

#include <riscv_vector.h> // `vuint32m1_t`, `__riscv_vaeskf2_vi_u32m1`

#if defined(__cplusplus)
extern "C" {
#endif

/*  @c STRINGZILLA_TARGET_RVVCRYPTO covers @c Zvkned, @c Zvknhb and @c Zvkg together, and
 *  @c sz_capabilities probes all three, so the hash steps below reach for `vghsh.vv` and `vgmul.vv`
 *  unconditionally. RVA23 sells the NIST algorithms only as @c Zvkng, which bundles GHASH in, so no
 *  conformant part reaches this file without it. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v,+zvkned,+zvkg"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v,+zvkned,+zvkg")
#endif

#pragma region Block Element Groups

/**
 *  @brief Loads one 16-byte block into element group zero of a vector register.
 *  @param[in] bytes The 16 bytes, at any alignment.
 *  @return The block, byte zero in the least significant position of the group.
 *
 *  Byte loads rather than word loads because every buffer this backend reads from is a @c sz_u8_t
 *  array whose alignment the caller chooses, and an element-width load may fault on an
 *  implementation without the misaligned-access extension.
 */
STRINGZILLA_INLINE vuint32m1_t sz_aes256_block_load_rvvcrypto_(sz_u8_t const *bytes) {
    return __riscv_vreinterpret_v_u8m1_u32m1(__riscv_vle8_v_u8m1(bytes, STRINGZILLA_AES_BLOCK_LENGTH));
}

/**
 *  @brief Writes element group zero of a vector register out as 16 bytes.
 *  @param[out] bytes Receives the 16 bytes, at any alignment.
 *  @param[in] block_u32m1 The block to store.
 */
STRINGZILLA_INLINE void sz_aes256_block_store_rvvcrypto_(sz_u8_t *bytes, vuint32m1_t block_u32m1) {
    __riscv_vse8_v_u8m1(bytes, __riscv_vreinterpret_v_u32m1_u8m1(block_u32m1), STRINGZILLA_AES_BLOCK_LENGTH);
}

/**
 *  @brief Extracts one 128-bit element group from a wide register into element group zero.
 *  @param[in] blocks_u32m4 The wide register.
 *  @param[in] block_ordinal Which element group to take, counting from zero.
 *  @param[in] vector_length Active lanes in @p blocks_u32m4.
 *  @return The requested group, ready for a hash or a store.
 *
 *  A slide keeps the value in registers.
 */
STRINGZILLA_INLINE vuint32m1_t sz_aes256_group_extract_rvvcrypto_(vuint32m4_t blocks_u32m4, sz_size_t block_ordinal,
                                                                  sz_size_t vector_length) {
    vuint32m4_t const slid_u32m4 = __riscv_vslidedown_vx_u32m4(blocks_u32m4, block_ordinal * 4, vector_length);
    return __riscv_vget_v_u32m4_u32m1(slid_u32m4, 0);
}

/**
 *  @brief Copies the twelve nonce bytes into the leading bytes of a counter block.
 *  @param[out] counter_block Receives the nonce; its trailing index word is left for the
 *      caller to write.
 *  @param[in] nonce The twelve nonce bytes.
 *
 *  The destination is a sixteen-byte buffer that a later load reads back, not a register, so this
 *  is a length-limited load paired with a length-limited store.
 */
STRINGZILLA_INLINE void sz_aes256_counter_nonce_store_rvvcrypto_(sz_u8_t *counter_block, sz_u8_t const *nonce) {
    __riscv_vse8_v_u8m1(counter_block, __riscv_vle8_v_u8m1(nonce, 12), 12);
}

/**
 *  @brief Loads a partial block zero-padded to the full sixteen bytes.
 *  @param[in] partial The pending bytes.
 *  @param[in] buffered How many of them are live, below sixteen.
 *  @return The block, with everything past @p buffered zero.
 *
 *  A length-limited load reads the live bytes and a merge supplies zeroes above them, so the
 *  padding is implicit and neither a staging buffer nor a byte loop is needed.
 */
STRINGZILLA_INLINE vuint32m1_t sz_aes256_block_load_padded_rvvcrypto_(sz_u8_t const *partial, sz_size_t buffered) {
    vuint8m1_t const zeros_u8m1 = __riscv_vmv_v_x_u8m1(0, STRINGZILLA_AES_BLOCK_LENGTH);
    vuint8m1_t const loaded_u8m1 = __riscv_vle8_v_u8m1_tu(zeros_u8m1, partial, buffered);
    return __riscv_vreinterpret_v_u8m1_u32m1(loaded_u8m1);
}

/** Compares two tags in constant time; @c sz_true_k when all sixteen bytes match. */
STRINGZILLA_INLINE sz_bool_t sz_aes256_tag_equal_rvvcrypto_(sz_u8_t const *first, sz_u8_t const *second) {
    sz_size_t const vector_length = STRINGZILLA_AES_BLOCK_LENGTH;
    vuint8m1_t const first_u8m1 = __riscv_vle8_v_u8m1(first, vector_length);
    vuint8m1_t const second_u8m1 = __riscv_vle8_v_u8m1(second, vector_length);
    vbool8_t const differing_b8 = __riscv_vmsne_vv_u8m1_b8(first_u8m1, second_u8m1, vector_length);
    return __riscv_vcpop_m_b8(differing_b8, vector_length) == 0 ? sz_true_k : sz_false_k;
}

/**
 *  @brief Byte offsets that replicate a 16-byte element group across every group of
 *      a wide register.
 *  @param[in] vector_length Active lanes, always a multiple of four.
 *  @return Lane @c i holds <tt>(i mod 4) * 4</tt>, the byte offset of its word within a single block.
 */
STRINGZILLA_INLINE vuint32m4_t sz_aes256_broadcast_offsets_rvvcrypto_(sz_size_t vector_length) {
    vuint32m4_t const lane_index_u32m4 = __riscv_vid_v_u32m4(vector_length);
    return __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(lane_index_u32m4, 3, vector_length), 2, vector_length);
}

#pragma endregion Block Element Groups

#pragma region Key Schedule

STRINGZILLA_INLINE void sz_aes256_key_init_rvvcrypto_(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)]) {
    sz_size_t const vector_length = 4;
    vuint32m1_t const round_0_u32m1 = sz_aes256_block_load_rvvcrypto_(secret);
    vuint32m1_t const round_1_u32m1 = sz_aes256_block_load_rvvcrypto_(secret + 16);
    vuint32m1_t const round_2_u32m1 = __riscv_vaeskf2_vi_u32m1(round_0_u32m1, round_1_u32m1, 2, vector_length);
    vuint32m1_t const round_3_u32m1 = __riscv_vaeskf2_vi_u32m1(round_1_u32m1, round_2_u32m1, 3, vector_length);
    vuint32m1_t const round_4_u32m1 = __riscv_vaeskf2_vi_u32m1(round_2_u32m1, round_3_u32m1, 4, vector_length);
    vuint32m1_t const round_5_u32m1 = __riscv_vaeskf2_vi_u32m1(round_3_u32m1, round_4_u32m1, 5, vector_length);
    vuint32m1_t const round_6_u32m1 = __riscv_vaeskf2_vi_u32m1(round_4_u32m1, round_5_u32m1, 6, vector_length);
    vuint32m1_t const round_7_u32m1 = __riscv_vaeskf2_vi_u32m1(round_5_u32m1, round_6_u32m1, 7, vector_length);
    vuint32m1_t const round_8_u32m1 = __riscv_vaeskf2_vi_u32m1(round_6_u32m1, round_7_u32m1, 8, vector_length);
    vuint32m1_t const round_9_u32m1 = __riscv_vaeskf2_vi_u32m1(round_7_u32m1, round_8_u32m1, 9, vector_length);
    vuint32m1_t const round_10_u32m1 = __riscv_vaeskf2_vi_u32m1(round_8_u32m1, round_9_u32m1, 10, vector_length);
    vuint32m1_t const round_11_u32m1 = __riscv_vaeskf2_vi_u32m1(round_9_u32m1, round_10_u32m1, 11, vector_length);
    vuint32m1_t const round_12_u32m1 = __riscv_vaeskf2_vi_u32m1(round_10_u32m1, round_11_u32m1, 12, vector_length);
    vuint32m1_t const round_13_u32m1 = __riscv_vaeskf2_vi_u32m1(round_11_u32m1, round_12_u32m1, 13, vector_length);
    vuint32m1_t const round_14_u32m1 = __riscv_vaeskf2_vi_u32m1(round_12_u32m1, round_13_u32m1, 14, vector_length);

    __riscv_vse32_v_u32m1(key->round_keys + 0, round_0_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 4, round_1_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 8, round_2_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 12, round_3_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 16, round_4_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 20, round_5_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 24, round_6_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 28, round_7_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 32, round_8_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 36, round_9_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 40, round_10_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 44, round_11_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 48, round_12_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 52, round_13_u32m1, vector_length);
    __riscv_vse32_v_u32m1(key->round_keys + 56, round_14_u32m1, vector_length);
}

#if STRINGZILLA_TARGET_RVVCRYPTO

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_key_init_rvvcrypto(sz_aes256_key_t *key, sz_u8_t const secret[sz_at_least_(32)],
                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_key_init_rvvcrypto_(key, secret);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion Key Schedule

/*  Round keys reach a wide register through an indexed load rather than through the `.vs` forms of
 *  the AES instructions, which take element group zero of their second operand and apply it to
 *  every group of the first, and which are the natural spelling for this. GCC 14 lowers `vaesem.vs`
 *  under a @c vsetvli carrying the LMUL of the key operand instead of the LMUL of the state, so the
 *  vector length is clamped to one element group and every block past the first leaves the pipeline
 *  untransformed. Clang lowers the same intrinsic correctly. The indexed load costs one instruction
 *  per round key, exactly what the unit-stride load feeding a `.vs` form would cost, so nothing is
 *  given up by staying on the `.vv` forms and both compilers then agree. */
#pragma region Block Encryption

/** Applies one middle round to a single block, reading its round key from the schedule. */
STRINGZILLA_INLINE vuint32m1_t sz_aes256_round_rvvcrypto_(vuint32m1_t block_u32m1, sz_u32_t const *round_key,
                                                          sz_size_t vector_length) {
    return __riscv_vaesem_vv_u32m1(block_u32m1, __riscv_vle32_v_u32m1(round_key, vector_length), vector_length);
}

/** Applies one middle round to every element group, broadcasting its round key across them. */
STRINGZILLA_INLINE vuint32m4_t sz_aes256_round_wide_rvvcrypto_(vuint32m4_t blocks_u32m4, sz_u32_t const *round_key,
                                                               vuint32m4_t broadcast_offsets_u32m4,
                                                               sz_size_t vector_length) {
    return __riscv_vaesem_vv_u32m4(
        blocks_u32m4, __riscv_vluxei32_v_u32m4(round_key, broadcast_offsets_u32m4, vector_length), vector_length);
}

/**
 *  @brief Encrypts one block held in element group zero.
 *  @param[in] key The expanded schedule.
 *  @param[in] block_u32m1 The 16 plaintext bytes.
 *  @return The 16 ciphertext bytes.
 */
STRINGZILLA_INLINE vuint32m1_t sz_aes256_block_encrypt_rvvcrypto_(sz_aes256_key_t const *key, vuint32m1_t block_u32m1) {
    sz_size_t const vector_length = 4;
    block_u32m1 = __riscv_vxor_vv_u32m1(block_u32m1, __riscv_vle32_v_u32m1(key->round_keys + 0, vector_length),
                                        vector_length);
    // The thirteen middle rounds are written out rather than looped, because a loop leaves the
    // unrolling to the optimizer and the optimizer only does it at `-O3`.
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 4, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 8, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 12, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 16, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 20, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 24, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 28, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 32, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 36, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 40, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 44, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 48, vector_length);
    block_u32m1 = sz_aes256_round_rvvcrypto_(block_u32m1, key->round_keys + 52, vector_length);
    return __riscv_vaesef_vv_u32m1(block_u32m1, __riscv_vle32_v_u32m1(key->round_keys + 56, vector_length),
                                   vector_length);
}

/**
 *  @brief Encrypts every element group of a wide register under one schedule.
 *  @param[in] key The expanded schedule.
 *  @param[in] blocks_u32m4 One plaintext block per element group.
 *  @param[in] broadcast_offsets_u32m4 Offsets from @c sz_aes256_broadcast_offsets_rvvcrypto_.
 *  @param[in] vector_length Active lanes, four per block.
 *  @return One ciphertext block per element group.
 */
STRINGZILLA_INLINE vuint32m4_t sz_aes256_blocks_encrypt_rvvcrypto_(sz_aes256_key_t const *key, vuint32m4_t blocks_u32m4,
                                                                   vuint32m4_t broadcast_offsets_u32m4,
                                                                   sz_size_t vector_length) {
    blocks_u32m4 = __riscv_vxor_vv_u32m4(
        blocks_u32m4, __riscv_vluxei32_v_u32m4(key->round_keys, broadcast_offsets_u32m4, vector_length), vector_length);
    // Written out rather than looped, for the same reason as the single-block path above.
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 4, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 8, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 12, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 16, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 20, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 24, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 28, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 32, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 36, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 40, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 44, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 48, broadcast_offsets_u32m4,
                                                   vector_length);
    blocks_u32m4 = sz_aes256_round_wide_rvvcrypto_(blocks_u32m4, key->round_keys + 52, broadcast_offsets_u32m4,
                                                   vector_length);
    return __riscv_vaesef_vv_u32m4(
        blocks_u32m4, __riscv_vluxei32_v_u32m4(key->round_keys + 56, broadcast_offsets_u32m4, vector_length),
        vector_length);
}

#pragma endregion Block Encryption

#pragma region Counter Blocks

/** Reads the big-endian 32-bit block index occupying the last four bytes of a counter block. */
STRINGZILLA_INLINE sz_u32_t sz_aes256_counter_index_load_rvvcrypto_(sz_u8_t const *block) {
    return ((sz_u32_t)block[12] << 24) | ((sz_u32_t)block[13] << 16) | ((sz_u32_t)block[14] << 8) | (sz_u32_t)block[15];
}

/** Writes the big-endian 32-bit block index into the last four bytes of a counter block. */
STRINGZILLA_INLINE void sz_aes256_counter_index_store_rvvcrypto_(sz_u8_t *block, sz_u32_t block_index) {
    block[12] = (sz_u8_t)(block_index >> 24);
    block[13] = (sz_u8_t)(block_index >> 16);
    block[14] = (sz_u8_t)(block_index >> 8);
    block[15] = (sz_u8_t)(block_index >> 0);
}

/** Reverses the four bytes of every lane, turning a native counter into its big-endian image. */
STRINGZILLA_INLINE vuint32m4_t sz_u32m4_bytes_reverse_rvvcrypto_(vuint32m4_t value_u32m4, sz_size_t vector_length) {
    vuint32m4_t const highest_u32m4 = __riscv_vsll_vx_u32m4(value_u32m4, 24, vector_length);
    vuint32m4_t const higher_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsll_vx_u32m4(value_u32m4, 8, vector_length),
                                                           0x00FF0000u, vector_length);
    vuint32m4_t const lower_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(value_u32m4, 8, vector_length),
                                                          0x0000FF00u, vector_length);
    vuint32m4_t const lowest_u32m4 = __riscv_vsrl_vx_u32m4(value_u32m4, 24, vector_length);
    return __riscv_vor_vv_u32m4(__riscv_vor_vv_u32m4(highest_u32m4, higher_u32m4, vector_length),
                                __riscv_vor_vv_u32m4(lower_u32m4, lowest_u32m4, vector_length), vector_length);
}

/**
 *  @brief Builds a run of consecutive counter blocks, one per element group.
 *  @param[in] counter_block Any block carrying the 12 nonce bytes; its own index bytes are ignored.
 *  @param[in] first_index Block index of element group zero; later groups count up and
 *      wrap at 2³².
 *  @param[in] broadcast_offsets_u32m4 Offsets from @c sz_aes256_broadcast_offsets_rvvcrypto_.
 *  @param[in] vector_length Active lanes, four per block.
 *  @return The counter blocks, ready to encrypt.
 *
 *  The nonce is identical in every group, so one indexed load replicates it, and only the fourth
 *  lane of each group differs.
 */
STRINGZILLA_INLINE vuint32m4_t sz_aes256_counters_build_rvvcrypto_(sz_u8_t const *counter_block, sz_u32_t first_index,
                                                                   vuint32m4_t broadcast_offsets_u32m4,
                                                                   sz_size_t vector_length) {
    sz_u128_vec_t staged_block_vec;
    vuint32m4_t lane_index_u32m4, block_ordinal_u32m4, index_u32m4, blocks_u32m4;
    vbool8_t index_lane_b8;

    sz_aes256_block_store_rvvcrypto_(staged_block_vec.u8s, sz_aes256_block_load_rvvcrypto_(counter_block));
    lane_index_u32m4 = __riscv_vid_v_u32m4(vector_length);
    blocks_u32m4 = __riscv_vluxei32_v_u32m4(staged_block_vec.u32s, broadcast_offsets_u32m4, vector_length);
    block_ordinal_u32m4 = __riscv_vsrl_vx_u32m4(lane_index_u32m4, 2, vector_length);
    index_u32m4 = __riscv_vadd_vx_u32m4(block_ordinal_u32m4, first_index, vector_length);
    index_lane_b8 = __riscv_vmseq_vx_u32m4_b8(__riscv_vand_vx_u32m4(lane_index_u32m4, 3, vector_length), 3,
                                              vector_length);
    return __riscv_vmerge_vvm_u32m4(blocks_u32m4, sz_u32m4_bytes_reverse_rvvcrypto_(index_u32m4, vector_length),
                                    index_lane_b8, vector_length);
}

#pragma endregion Counter Blocks

#pragma region Galois Hashing

/**
 *  @brief Exclusive-ors a block into the running hash and multiplies by the subkey.
 *  @param[in] accumulator_u32m1 The running hash.
 *  @param[in] block_u32m1 The block to absorb.
 *  @param[in] subkey_u32m1 The hash subkey @c H.
 *  @return The updated hash.
 *
 *  @c Zvkg carries the bit reflection GCM is defined over inside the instruction, so the three
 *  operands are the sixteen hash bytes in memory order and no shuffle stands between a load
 *  and the multiply.
 */
STRINGZILLA_INLINE vuint32m1_t sz_ghash_absorb_rvvcrypto_(vuint32m1_t accumulator_u32m1, vuint32m1_t block_u32m1,
                                                          vuint32m1_t subkey_u32m1) {
    return __riscv_vghsh_vv_u32m1(accumulator_u32m1, subkey_u32m1, block_u32m1, 4);
}

/**
 *  @brief Multiplies the running hash by the subkey without absorbing anything.
 *  @param[in] accumulator_u32m1 The value to multiply.
 *  @param[in] subkey_u32m1 The hash subkey @c H.
 *  @return The product.
 */
STRINGZILLA_INLINE vuint32m1_t sz_ghash_multiply_rvvcrypto_(vuint32m1_t accumulator_u32m1, vuint32m1_t subkey_u32m1) {
    return __riscv_vgmul_vv_u32m1(accumulator_u32m1, subkey_u32m1, 4);
}

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_gcm_key_init_rvvcrypto(sz_aes256_gcm_key_t *key,
                                                             sz_u8_t const secret[sz_at_least_(32)],
                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);

    sz_size_t const vector_length = 4;

    sz_size_t power_index;
    vuint32m1_t subkey_u32m1, power_u32m1;

    sz_aes256_key_init_rvvcrypto_(&key->block, secret);
    subkey_u32m1 = sz_aes256_block_encrypt_rvvcrypto_(&key->block, __riscv_vmv_v_x_u32m1(0, vector_length));
    sz_aes256_block_store_rvvcrypto_(key->powers, subkey_u32m1);

    power_u32m1 = subkey_u32m1;
    for (power_index = 1; power_index != 8; ++power_index) {
        power_u32m1 = sz_ghash_multiply_rvvcrypto_(power_u32m1, subkey_u32m1);
        sz_aes256_block_store_rvvcrypto_(key->powers + power_index * STRINGZILLA_AES_BLOCK_LENGTH, power_u32m1);
    }
    return sz_success_k;
}

#pragma endregion Galois Hashing

#pragma region Counter Mode

STRINGZILLA_API sz_status_t sz_aes256_ctr_xor_rvvcrypto(sz_aes256_key_t const *key,
                                                        sz_u8_t const nonce[sz_at_least_(12)], sz_u64_t byte_offset,
                                                        sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_assert_no_overlap_(target, length, text, length);

    // Bytes past this nonce's last block continue under the next one, in a call of their own
    sz_u8_t carried_nonce[12];
    sz_size_t const reach = sz_aes256_ctr_carry_(nonce, byte_offset, length, carried_nonce);
    if (reach != length)
        sz_unused_(sz_aes256_ctr_xor_rvvcrypto(key, nonce, byte_offset + reach, text + reach, length - reach,
                                               target + reach, stream));
    nonce = carried_nonce, length = reach;

    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)target;
    sz_size_t const maximum_vector_length = __riscv_vsetvlmax_e32m4();
    sz_size_t const maximum_blocks_per_pass = maximum_vector_length / 4;
    vuint32m4_t const broadcast_offsets_u32m4 = sz_aes256_broadcast_offsets_rvvcrypto_(maximum_vector_length);
    sz_u128_vec_t counter_block_vec, keystream_block_vec;
    sz_u32_t block_index = (sz_u32_t)(byte_offset / STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t within_block = (sz_size_t)(byte_offset % STRINGZILLA_AES_BLOCK_LENGTH);
    sz_size_t produced = 0;

    sz_aes256_counter_nonce_store_rvvcrypto_(counter_block_vec.u8s, nonce);
    sz_aes256_counter_index_store_rvvcrypto_(counter_block_vec.u8s, block_index);

    while (produced != length) {
        sz_size_t const remaining = length - produced;
        if (within_block == 0 && remaining >= STRINGZILLA_AES_BLOCK_LENGTH) {
            sz_size_t blocks = remaining / STRINGZILLA_AES_BLOCK_LENGTH;
            sz_size_t vector_length, byte_count;
            vuint32m4_t counters_u32m4, keystream_u32m4, text_u32m4;
            if (blocks > maximum_blocks_per_pass) blocks = maximum_blocks_per_pass;
            vector_length = blocks * 4;
            byte_count = blocks * STRINGZILLA_AES_BLOCK_LENGTH;

            counters_u32m4 = sz_aes256_counters_build_rvvcrypto_(counter_block_vec.u8s, block_index,
                                                                 broadcast_offsets_u32m4, vector_length);
            keystream_u32m4 = sz_aes256_blocks_encrypt_rvvcrypto_(key, counters_u32m4, broadcast_offsets_u32m4,
                                                                  vector_length);
            text_u32m4 = __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vle8_v_u8m4(input_bytes + produced, byte_count));
            __riscv_vse8_v_u8m4(
                output_bytes + produced,
                __riscv_vreinterpret_v_u32m4_u8m4(__riscv_vxor_vv_u32m4(text_u32m4, keystream_u32m4, vector_length)),
                byte_count);

            block_index += (sz_u32_t)blocks;
            produced += byte_count;
        }
        else {
            sz_aes256_counter_index_store_rvvcrypto_(counter_block_vec.u8s, block_index);
            sz_aes256_block_store_rvvcrypto_(
                keystream_block_vec.u8s,
                sz_aes256_block_encrypt_rvvcrypto_(key, sz_aes256_block_load_rvvcrypto_(counter_block_vec.u8s)));
            for (; within_block != STRINGZILLA_AES_BLOCK_LENGTH && produced != length; ++within_block, ++produced)
                output_bytes[produced] = (sz_u8_t)(input_bytes[produced] ^ keystream_block_vec.u8s[within_block]);
            within_block = 0;
            ++block_index;
        }
    }
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion Counter Mode

#pragma region Streaming Interface

/**
 *  @brief Overwrites a finished state so the key schedule it embeds does not outlive the call.
 *
 *  The size is known at compile time but the register width is not, so the length-agnostic
 *  @c vsetvl idiom drives the store loop: each iteration asks for as many bytes as the machine will
 *  take and the last one narrows itself, which reaches the end of a 472-byte state without a scalar
 *  epilogue and without ever writing past it.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_state_scrub_rvvcrypto_(sz_aes256_gcm_state_t *state) {
    sz_u8_t *bytes = (sz_u8_t *)state;
    sz_size_t remaining = sizeof(*state);
    while (remaining != 0) {
        sz_size_t const vector_length = __riscv_vsetvl_e8m8(remaining);
        __riscv_vse8_v_u8m8(bytes, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
        bytes += vector_length;
        remaining -= vector_length;
    }
    sz_keep_alive_(state);
}

/** Prepares the payload both directions share: counter block, tag mask and empty carries. */
STRINGZILLA_INLINE void sz_aes256_gcm_begin_rvvcrypto_(sz_aes256_gcm_state_t *state, sz_aes256_gcm_key_t const *key,
                                                       sz_u8_t const nonce[sz_at_least_(12)]) {
    vuint32m1_t const zeros_u32m1 = __riscv_vreinterpret_v_u8m1_u32m1(
        __riscv_vmv_v_x_u8m1(0, STRINGZILLA_AES_BLOCK_LENGTH));

    state->key = *key;
    // Three sixteen-byte fields cleared as three vector stores rather than forty-eight scalar ones.
    sz_aes256_block_store_rvvcrypto_(state->accumulator, zeros_u32m1);
    sz_aes256_block_store_rvvcrypto_(state->partial, zeros_u32m1);
    sz_aes256_block_store_rvvcrypto_(state->keystream, zeros_u32m1);

    // With a twelve-byte nonce the initial counter block is the nonce followed by a one, and the value
    // encrypted under it masks the finished hash. Data blocks start one past it.
    sz_aes256_counter_nonce_store_rvvcrypto_(state->counter, nonce);
    sz_aes256_counter_index_store_rvvcrypto_(state->counter, 1u);
    sz_aes256_block_store_rvvcrypto_(
        state->tag_mask,
        sz_aes256_block_encrypt_rvvcrypto_(&state->key.block, sz_aes256_block_load_rvvcrypto_(state->counter)));

    state->associated_length = 0;
    state->text_length = 0;
    state->buffered = 0;
    state->keystream_used = STRINGZILLA_AES_BLOCK_LENGTH; // ? Forces the first message byte to derive a fresh block
}

/** Absorbs associated data into the payload both directions share. */
STRINGZILLA_INLINE void sz_aes256_gcm_associate_rvvcrypto_(sz_aes256_gcm_state_t *state, sz_cptr_t text,
                                                           sz_size_t length) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    vuint32m1_t const subkey_u32m1 = sz_aes256_block_load_rvvcrypto_(state->key.powers);
    vuint32m1_t accumulator_u32m1 = sz_aes256_block_load_rvvcrypto_(state->accumulator);
    sz_size_t consumed = 0;

    // Associated data is hashed but never encrypted, so a whole block hashes straight out of the
    // caller's buffer and only a partial one is completed in `partial`.
    while (consumed != length) {
        if (state->buffered == 0 && length - consumed >= STRINGZILLA_AES_BLOCK_LENGTH) {
            accumulator_u32m1 = sz_ghash_absorb_rvvcrypto_(
                accumulator_u32m1, sz_aes256_block_load_rvvcrypto_(input_bytes + consumed), subkey_u32m1);
            consumed += STRINGZILLA_AES_BLOCK_LENGTH;
            state->associated_length += STRINGZILLA_AES_BLOCK_LENGTH;
        }
        else {
            sz_size_t const wanted_bytes = STRINGZILLA_AES_BLOCK_LENGTH - state->buffered;
            sz_size_t const taken_bytes = length - consumed < wanted_bytes ? length - consumed : wanted_bytes;
            // One store, as hashing reads the block whole and would stall on byte stores
            __riscv_vse8_v_u8m1(state->partial + state->buffered,
                                __riscv_vle8_v_u8m1(input_bytes + consumed, taken_bytes), taken_bytes);
            state->buffered = (sz_u8_t)(state->buffered + taken_bytes);
            consumed += taken_bytes;
            state->associated_length += taken_bytes;
            if (state->buffered == STRINGZILLA_AES_BLOCK_LENGTH) {
                accumulator_u32m1 = sz_ghash_absorb_rvvcrypto_(
                    accumulator_u32m1, sz_aes256_block_load_rvvcrypto_(state->partial), subkey_u32m1);
                state->buffered = 0;
            }
        }
    }

    sz_aes256_block_store_rvvcrypto_(state->accumulator, accumulator_u32m1);
}

/**
 *  @brief Absorbs whatever @c partial holds, zero padded to a full block, and empties it.
 *  @param[in,out] state The state, whose @c buffered count is cleared.
 *  @param[in] accumulator_u32m1 The running hash.
 *  @param[in] subkey_u32m1 The hash subkey @c H.
 *  @return The updated hash, unchanged when nothing was pending.
 */
STRINGZILLA_INLINE vuint32m1_t sz_aes256_gcm_flush_partial_rvvcrypto_(sz_aes256_gcm_state_t *state,
                                                                      vuint32m1_t accumulator_u32m1,
                                                                      vuint32m1_t subkey_u32m1) {
    vuint32m1_t padded_u32m1;
    if (state->buffered == 0) return accumulator_u32m1;
    padded_u32m1 = sz_aes256_block_load_padded_rvvcrypto_(state->partial, (sz_size_t)state->buffered);
    state->buffered = 0;
    return sz_ghash_absorb_rvvcrypto_(accumulator_u32m1, padded_u32m1, subkey_u32m1);
}

/**
 *  @brief Transforms a chunk and absorbs its ciphertext, whichever side of the call that is.
 *  @param[in,out] state The state.
 *  @param[in] text The chunk to transform.
 *  @param[in] length Bytes in the chunk.
 *  @param[out] output Receives the transformed bytes.
 *  @param[in] direction Which buffer the hash absorbs.
 *
 *  Two sixteen-byte rhythms run underneath a caller's arbitrary chunk sizes, and neither may
 *  restart at a chunk boundary, so the wide path opens only where both are already on a block edge
 *  and closes the moment fewer than sixteen bytes remain.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_transform_rvvcrypto_(sz_aes256_gcm_state_t *state, sz_cptr_t text,
                                                           sz_size_t length, sz_ptr_t output,
                                                           sz_aes256_gcm_direction_t direction) {
    sz_u8_t const *input_bytes = (sz_u8_t const *)text;
    sz_u8_t *output_bytes = (sz_u8_t *)output;
    sz_size_t const maximum_vector_length = __riscv_vsetvlmax_e32m4();
    sz_size_t const maximum_blocks_per_pass = maximum_vector_length / 4;
    vuint32m4_t const broadcast_offsets_u32m4 = sz_aes256_broadcast_offsets_rvvcrypto_(maximum_vector_length);
    vuint32m1_t const subkey_u32m1 = sz_aes256_block_load_rvvcrypto_(state->key.powers);
    vuint32m1_t accumulator_u32m1 = sz_aes256_block_load_rvvcrypto_(state->accumulator);
    sz_size_t produced = 0;
    sz_assert_no_overlap_(output, length, text, length);

    // Associated data ends the moment the first message byte arrives, and its tail needs padding.
    if (state->text_length == 0 && length != 0)
        accumulator_u32m1 = sz_aes256_gcm_flush_partial_rvvcrypto_(state, accumulator_u32m1, subkey_u32m1);

    while (produced != length) {
        sz_size_t const remaining = length - produced;
        if (state->keystream_used == STRINGZILLA_AES_BLOCK_LENGTH && state->buffered == 0 &&
            remaining >= STRINGZILLA_AES_BLOCK_LENGTH) {
            sz_u32_t const counter_index = sz_aes256_counter_index_load_rvvcrypto_(state->counter);
            sz_size_t blocks = remaining / STRINGZILLA_AES_BLOCK_LENGTH;
            sz_size_t vector_length, byte_count, block_ordinal;
            vuint32m4_t counters_u32m4, keystream_u32m4, text_u32m4, result_u32m4, ciphertext_u32m4;
            if (blocks > maximum_blocks_per_pass) blocks = maximum_blocks_per_pass;
            vector_length = blocks * 4;
            byte_count = blocks * STRINGZILLA_AES_BLOCK_LENGTH;

            counters_u32m4 = sz_aes256_counters_build_rvvcrypto_(state->counter, counter_index + 1u,
                                                                 broadcast_offsets_u32m4, vector_length);
            keystream_u32m4 = sz_aes256_blocks_encrypt_rvvcrypto_(&state->key.block, counters_u32m4,
                                                                  broadcast_offsets_u32m4, vector_length);
            text_u32m4 = __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vle8_v_u8m4(input_bytes + produced, byte_count));
            result_u32m4 = __riscv_vxor_vv_u32m4(text_u32m4, keystream_u32m4, vector_length);
            __riscv_vse8_v_u8m4(output_bytes + produced, __riscv_vreinterpret_v_u32m4_u8m4(result_u32m4), byte_count);

            ciphertext_u32m4 = direction == sz_aes256_gcm_decrypting_k ? text_u32m4 : result_u32m4;
            for (block_ordinal = 0; block_ordinal != blocks; ++block_ordinal)
                accumulator_u32m1 = sz_ghash_absorb_rvvcrypto_(
                    accumulator_u32m1,
                    sz_aes256_group_extract_rvvcrypto_(ciphertext_u32m4, block_ordinal, vector_length), subkey_u32m1);

            // The carried keystream is spent, and a byte-wise pass would have left the last block it
            // derived sitting in the state, so leave the same one there.
            sz_aes256_block_store_rvvcrypto_(
                state->keystream, sz_aes256_group_extract_rvvcrypto_(keystream_u32m4, blocks - 1, vector_length));
            sz_aes256_counter_index_store_rvvcrypto_(state->counter, counter_index + (sz_u32_t)blocks);
            state->text_length += byte_count;
            produced += byte_count;
        }
        else {
            if (state->keystream_used == STRINGZILLA_AES_BLOCK_LENGTH) {
                sz_u32_t const counter_index = sz_aes256_counter_index_load_rvvcrypto_(state->counter);
                sz_aes256_counter_index_store_rvvcrypto_(state->counter, counter_index + 1u);
                sz_aes256_block_store_rvvcrypto_(
                    state->keystream, sz_aes256_block_encrypt_rvvcrypto_(
                                          &state->key.block, sz_aes256_block_load_rvvcrypto_(state->counter)));
                state->keystream_used = 0;
            }
            {
                // Both offsets advance together, so one run covers the keystream and the pending block
                // alike. A length-limited load and store carry it without a byte at a time.
                sz_size_t const block_left = STRINGZILLA_AES_BLOCK_LENGTH - state->buffered;
                sz_size_t const remaining = length - produced;
                sz_size_t const run = remaining < block_left ? remaining : block_left;

                vuint8m1_t const spent_keystream_u8m1 = __riscv_vle8_v_u8m1(state->keystream + state->keystream_used,
                                                                            run);
                vuint8m1_t const plaintext_u8m1 = __riscv_vle8_v_u8m1(input_bytes + produced, run);
                vuint8m1_t const transformed_u8m1 = __riscv_vxor_vv_u8m1(plaintext_u8m1, spent_keystream_u8m1, run);
                __riscv_vse8_v_u8m1(output_bytes + produced, transformed_u8m1, run);

                vuint8m1_t const ciphertext_u8m1 = direction == sz_aes256_gcm_decrypting_k ? plaintext_u8m1
                                                                                           : transformed_u8m1;
                __riscv_vse8_v_u8m1(state->partial + state->buffered, ciphertext_u8m1, run);

                state->buffered = (sz_u8_t)(state->buffered + run);
                state->keystream_used = (sz_u8_t)(state->keystream_used + run);
                state->text_length += run;
                produced += run;
                if (state->buffered == STRINGZILLA_AES_BLOCK_LENGTH) {
                    accumulator_u32m1 = sz_ghash_absorb_rvvcrypto_(
                        accumulator_u32m1, sz_aes256_block_load_rvvcrypto_(state->partial), subkey_u32m1);
                    state->buffered = 0;
                }
            }
        }
    }

    sz_aes256_block_store_rvvcrypto_(state->accumulator, accumulator_u32m1);
}

/**
 *  @brief Folds the pending block and the length block into the hash, then masks it into a tag.
 *  @param[in] state The finished state, left untouched.
 *  @param[out] tag Receives the 16 authentication bytes.
 */
STRINGZILLA_INLINE void sz_aes256_gcm_digest_rvvcrypto_(sz_aes256_gcm_state_t const *state,
                                                        sz_u8_t tag[sz_at_least_(16)]) {
    vuint32m1_t const subkey_u32m1 = sz_aes256_block_load_rvvcrypto_(state->key.powers);
    vuint32m1_t accumulator_u32m1 = sz_aes256_block_load_rvvcrypto_(state->accumulator);
    sz_u128_vec_t staged_block_vec;

    // Whatever is still pending gets padded here: an associated-data tail when the message was empty,
    // or the message's own trailing ciphertext bytes otherwise. The state is not ours to modify, so the
    // padding is implicit in the load rather than written back into `partial`.
    if (state->buffered != 0)
        accumulator_u32m1 = sz_ghash_absorb_rvvcrypto_(
            accumulator_u32m1, sz_aes256_block_load_padded_rvvcrypto_(state->partial, (sz_size_t)state->buffered),
            subkey_u32m1);

    sz_aes256_gcm_lengths_serial_(&staged_block_vec, state->associated_length, state->text_length);
    accumulator_u32m1 = sz_ghash_absorb_rvvcrypto_(accumulator_u32m1,
                                                   sz_aes256_block_load_rvvcrypto_(staged_block_vec.u8s), subkey_u32m1);
    accumulator_u32m1 = __riscv_vxor_vv_u32m1(accumulator_u32m1, sz_aes256_block_load_rvvcrypto_(state->tag_mask), 4);
    sz_aes256_block_store_rvvcrypto_(tag, accumulator_u32m1);
}

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_init_rvvcrypto(sz_aes256_gcm_encryptor_t *encryptor,
                                                                   sz_aes256_gcm_key_t const *key,
                                                                   sz_u8_t const nonce[sz_at_least_(12)],
                                                                   sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_rvvcrypto_(&encryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_associate_rvvcrypto(sz_aes256_gcm_encryptor_t *encryptor,
                                                                        sz_cptr_t text, sz_size_t length,
                                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (encryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_rvvcrypto_(&encryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_update_rvvcrypto(sz_aes256_gcm_encryptor_t *encryptor,
                                                                     sz_cptr_t text, sz_size_t length, sz_ptr_t target,
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_rvvcrypto_(&encryptor->state, text, length, target, sz_aes256_gcm_encrypting_k);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_encryptor_digest_rvvcrypto(sz_aes256_gcm_encryptor_t *encryptor,
                                                                     sz_u8_t tag[sz_at_least_(16)],
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(encryptor->state.text_length, 0)) return sz_overflow_risk_k;
    sz_aes256_gcm_digest_rvvcrypto_(&encryptor->state, tag);
    sz_aes256_gcm_end_(&encryptor->state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_init_rvvcrypto(sz_aes256_gcm_decryptor_t *decryptor,
                                                                   sz_aes256_gcm_key_t const *key,
                                                                   sz_u8_t const nonce[sz_at_least_(12)],
                                                                   sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_aes256_gcm_begin_rvvcrypto_(&decryptor->state, key, nonce);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_associate_rvvcrypto(sz_aes256_gcm_decryptor_t *decryptor,
                                                                        sz_cptr_t text, sz_size_t length,
                                                                        sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (decryptor->state.text_length != 0) return sz_unexpected_dimensions_k;
    sz_aes256_gcm_associate_rvvcrypto_(&decryptor->state, text, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_update_unverified_rvvcrypto(sz_aes256_gcm_decryptor_t *decryptor,
                                                                                sz_cptr_t text, sz_size_t length,
                                                                                sz_ptr_t target, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(decryptor->state.text_length, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_transform_rvvcrypto_(&decryptor->state, text, length, target, sz_aes256_gcm_decrypting_k);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_CIPHER

STRINGZILLA_INLINE sz_status_t sz_aes256_gcm_decryptor_verify_rvvcrypto_(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                         sz_u8_t const tag[sz_at_least_(16)]) {
    sz_u8_t expected[STRINGZILLA_AES_BLOCK_LENGTH];
    sz_aes256_gcm_digest_rvvcrypto_(&decryptor->state, expected);
    return sz_aes256_tag_equal_rvvcrypto_(expected, tag) == sz_true_k ? sz_success_k : sz_authentication_failed_k;
}

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_gcm_decryptor_verify_rvvcrypto(sz_aes256_gcm_decryptor_t const *decryptor,
                                                                     sz_u8_t const tag[sz_at_least_(16)],
                                                                     sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_aes256_gcm_decryptor_verify_rvvcrypto_(decryptor, tag);
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion Streaming Interface

#pragma region One Shot Interface

#if STRINGZILLA_FAMILY_CIPHER
STRINGZILLA_API sz_status_t sz_aes256_gcm_encrypt_rvvcrypto(sz_aes256_gcm_key_t const *key,
                                                            sz_u8_t const nonce[sz_at_least_(12)], sz_cptr_t associated,
                                                            sz_size_t associated_length, sz_cptr_t text,
                                                            sz_size_t length, sz_ptr_t target,
                                                            sz_u8_t tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_encryptor_t encryptor;
    sz_aes256_gcm_begin_rvvcrypto_(&encryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_rvvcrypto_(&encryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_rvvcrypto_(&encryptor.state, text, length, target, sz_aes256_gcm_encrypting_k);
    sz_aes256_gcm_digest_rvvcrypto_(&encryptor.state, tag);
    sz_aes256_gcm_state_scrub_rvvcrypto_(&encryptor.state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_aes256_gcm_decrypt_rvvcrypto(sz_aes256_gcm_key_t const *key,
                                                            sz_u8_t const nonce[sz_at_least_(12)], sz_cptr_t associated,
                                                            sz_size_t associated_length, sz_cptr_t text,
                                                            sz_size_t length, sz_ptr_t target,
                                                            sz_u8_t const tag[sz_at_least_(16)], sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (!sz_aes256_gcm_fits_(0, length)) return sz_overflow_risk_k;
    sz_aes256_gcm_decryptor_t decryptor;
    sz_status_t verdict;
    sz_aes256_gcm_begin_rvvcrypto_(&decryptor.state, key, nonce);
    if (associated_length) sz_aes256_gcm_associate_rvvcrypto_(&decryptor.state, associated, associated_length);
    sz_aes256_gcm_transform_rvvcrypto_(&decryptor.state, text, length, target, sz_aes256_gcm_decrypting_k);
    verdict = sz_aes256_gcm_decryptor_verify_rvvcrypto_(&decryptor, tag);
    sz_aes256_gcm_state_scrub_rvvcrypto_(&decryptor.state);

    return sz_aes256_gcm_decrypt_finish_(verdict, target, length);
}
#endif // STRINGZILLA_FAMILY_CIPHER

#pragma endregion One Shot Interface

#endif // STRINGZILLA_TARGET_RVVCRYPTO

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_RISCV64_RVVCRYPTO_
#endif // STRINGZILLA_ARCH_RISCV64_

#endif // STRINGZILLA_CIPHER_RVVCRYPTO_H_
