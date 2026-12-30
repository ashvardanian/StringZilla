/**
 *  @file include/stringzilla/hash/metal.metal
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief The multi-state SHA-256 kernels on Apple GPUs, step for step those of <tt>hash/simt.cuh</tt>:
 *      one thread per message, each running the ordinary rounds in its own registers.
 *
 *  @sa include/stringzilla/hash/metal.h, which embeds and launches this source
 *  @sa include/stringzilla/hash/simt.cuh, the CUDA and ROCm sibling this mirrors
 */

/** The state of one message, laid out as @c sz_sha256_state_t. */
struct sz_sha256_state_metal_t {
    uchar block[64];
    uint hash[8];
    ulong total_length;
    uchar block_length;
    uchar padding[23];
};
static_assert(sizeof(sz_sha256_state_metal_t) == 128, "The state must match the host's");

/** The launch record the host copies in, as @c sz_sha256_arguments_metal_t on the host. */
struct sz_sha256_arguments_metal_t {
    ulong count, layout;
};

/** The serial @c sz_sha256_round_constants_ . */
constant uint sz_sha256_round_constants_metal_[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint sz_sha256_rotr_metal_(uint value, uint count) { return rotate(value, 32u - count); }

/** Compresses one block of 16 big-endian words in @p message into @p hash, rolling @p message
 *  forward as the schedule. */
inline void sz_sha256_compress_metal_(thread uint *hash, thread uint *message) {
    uint a = hash[0], b = hash[1], c = hash[2], d = hash[3], e = hash[4], f = hash[5], g = hash[6], h = hash[7];
#pragma unroll 64
    for (uint round = 0; round != 64; ++round) {
        if (round >= 16) {
            uint const older = message[(round - 15) & 15], newer = message[(round - 2) & 15];
            message[round & 15] += (sz_sha256_rotr_metal_(newer, 17) ^ sz_sha256_rotr_metal_(newer, 19) ^
                                    (newer >> 10)) +
                                   message[(round - 7) & 15] +
                                   (sz_sha256_rotr_metal_(older, 7) ^ sz_sha256_rotr_metal_(older, 18) ^ (older >> 3));
        }
        uint const first = h +
                           (sz_sha256_rotr_metal_(e, 6) ^ sz_sha256_rotr_metal_(e, 11) ^ sz_sha256_rotr_metal_(e, 25)) +
                           ((e & f) ^ (~e & g)) + sz_sha256_round_constants_metal_[round] + message[round & 15];
        uint const second = (sz_sha256_rotr_metal_(a, 2) ^ sz_sha256_rotr_metal_(a, 13) ^
                             sz_sha256_rotr_metal_(a, 22)) +
                            ((a & b) ^ (a & c) ^ (b & c));
        h = g, g = f, f = e, e = d + first, d = c, c = b, b = a, a = first + second;
    }
    hash[0] += a, hash[1] += b, hash[2] += c, hash[3] += d, hash[4] += e, hash[5] += f, hash[6] += g, hash[7] += h;
}

/** The 16 big-endian words of the block at @p bytes, at any alignment. */
inline void sz_sha256_load_block_metal_(device uchar const *bytes, thread uint *message) {
    device packed_uchar4 const *const words = (device packed_uchar4 const *)bytes;
#pragma unroll 16
    for (uint index = 0; index != 16; ++index) message[index] = as_type<uint>(uchar4(words[index]).wzyx);
}

/** Advances each state by its string, as @c sz_sha256_multistate_update_simt_ does. */
kernel void sz_sha256_multistate_update_metal_kernel_(device sz_sha256_state_metal_t *states [[buffer(0)]],
                                                      device uchar const *data [[buffer(1)]],
                                                      device uchar const *offsets [[buffer(2)]],
                                                      constant sz_sha256_arguments_metal_t &arguments [[buffer(3)]],
                                                      uint group [[threadgroup_position_in_grid]],
                                                      uint thread_index [[thread_index_in_threadgroup]],
                                                      uint threads [[threads_per_threadgroup]]) {
    ulong const lane = ulong(group) * threads + thread_index;
    if (lane >= arguments.count) return;
    sz_strings_tape_metal_t const texts = {data, offsets, arguments.layout};
    device sz_sha256_state_metal_t *const state = states + lane;
    device uchar const *text = sz_strings_start_metal_(texts, lane);
    ulong length = sz_strings_length_metal_(texts, lane);
    uint const buffered = state->block_length;
    state->total_length += length;
    if (buffered + length < 64) {
        for (uint index = 0; index != uint(length); ++index) state->block[buffered + index] = text[index];
        state->block_length = uchar(buffered + uint(length));
        return;
    }

    uint hash[8], message[16];
    for (uint index = 0; index != 8; ++index) hash[index] = state->hash[index];
    if (buffered) {
        uint const head = 64 - buffered;
        for (uint index = 0; index != head; ++index) state->block[buffered + index] = text[index];
        sz_sha256_load_block_metal_(state->block, message);
        sz_sha256_compress_metal_(hash, message);
        text += head, length -= head;
    }
    for (; length >= 64; text += 64, length -= 64)
        sz_sha256_load_block_metal_(text, message), sz_sha256_compress_metal_(hash, message);
    for (uint index = 0; index != uint(length); ++index) state->block[index] = text[index];
    state->block_length = uchar(length);
    for (uint index = 0; index != 8; ++index) state->hash[index] = hash[index];
}

/** Digests each state, leaving it open to more, as @c sz_sha256_multistate_digest_simt_ does. */
kernel void sz_sha256_multistate_digest_metal_kernel_(device sz_sha256_state_metal_t const *states [[buffer(0)]],
                                                      device packed_uchar4 *digests [[buffer(1)]],
                                                      constant sz_sha256_arguments_metal_t &arguments [[buffer(2)]],
                                                      uint group [[threadgroup_position_in_grid]],
                                                      uint thread_index [[thread_index_in_threadgroup]],
                                                      uint threads [[threads_per_threadgroup]]) {
    ulong const lane = ulong(group) * threads + thread_index;
    if (lane >= arguments.count) return;
    device sz_sha256_state_metal_t const *const state = states + lane;
    uint hash[8], message[16];
    for (uint index = 0; index != 8; ++index) hash[index] = state->hash[index];

    // Padding is assembled in big-endian words, so the buffered bytes never move through memory.
    uint const buffered = state->block_length;
    for (uint index = 0; index != 16; ++index) message[index] = 0;
    for (uint index = 0; index != buffered; ++index)
        message[index / 4] |= uint(state->block[index]) << (24 - 8 * (index % 4));
    message[buffered / 4] |= 0x80u << (24 - 8 * (buffered % 4));
    if (buffered >= 56) {
        sz_sha256_compress_metal_(hash, message);
        for (uint index = 0; index != 16; ++index) message[index] = 0;
    }
    ulong const bits = state->total_length * 8;
    message[14] = uint(bits >> 32), message[15] = uint(bits);
    sz_sha256_compress_metal_(hash, message);

    device packed_uchar4 *const digest = digests + lane * 8;
    for (uint index = 0; index != 8; ++index) digest[index] = packed_uchar4(as_type<uchar4>(hash[index]).wzyx);
}
