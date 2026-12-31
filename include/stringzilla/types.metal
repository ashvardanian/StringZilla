/**
 *  @file include/stringzilla/types.metal
 *  @author Ash Vardanian
 *  @date October 2, 2026
 *  @brief The MSL prelude every Metal family source is compiled behind: the helpers each kernel file
 *      would otherwise mirror on its own.
 *
 *  @sa include/stringzilla/metal.h, which embeds this and compiles it ahead of each family's source
 *
 *  The runtime compiler takes one source string and no include path, so <tt>metal.h</tt> embeds this file
 *  once and joins it with a family's <tt>metal.metal</tt> into the one string each library compiles from.
 *
 *  Kernels address memory through the buffers the host binds, one per block a call touches. A
 *  block's contents point inside it by host address, which @ref sz_reach_metal_ turns into the
 *  kernel's own against the host address the block was bound at.
 */
#include <metal_stdlib> // `simd_prefix_exclusive_sum`, `threadgroup_barrier`

using namespace metal;

typedef uchar sz_u8_t;
typedef ushort sz_u16_t;
typedef uint sz_u32_t;
typedef ulong sz_u64_t;
typedef uint sz_rune_t;

/** Lookup table storage in the Metal constant address space. */
#define STRINGZILLA_CONSTANT constant

/** Device-resident lookup table storage in the Metal constant address space. */
#define STRINGZILLA_DEVICE_CONSTANT constant

/** Aligns shared records to the same boundary as their host declarations. */
#define sz_align_(n) alignas(n)

/** Divides rounding up, as @c sz_size_divide_round_up does in the C headers MSL cannot include. */
template <typename scalar_type_>
constexpr scalar_type_ sz_size_divide_round_up_metal_(scalar_type_ number, scalar_type_ divisor) {
    return (number + divisor - 1) / divisor;
}

/** The address @p bytes past @p address, as @c sz_advance_bytes_ steps in the C headers, once per
 *  address space a kernel steps through. */
inline device void *sz_advance_bytes_metal_(device void *address, ulong bytes) {
    return (device uchar *)address + bytes;
}

inline threadgroup void *sz_advance_bytes_metal_(threadgroup void *address, ulong bytes) {
    return (threadgroup uchar *)address + bytes;
}

/** The read-only address @p bytes past @p address. */
inline device void const *sz_advance_bytes_const_metal_(device void const *address, ulong bytes) {
    return (device uchar const *)address + bytes;
}

/** One match, laid out as @c sz_match_t. */
struct sz_match_metal_t {
    ulong haystack_index, needle_index, byte_offset, byte_length;
};

/** The layout of a tape with 64-bit offsets, as @c sz_strings_u64_tape_k numbers it. */
constant ulong sz_strings_u64_tape_metal_k = 1;

/** A tape of @c sz_strings_view_t a kernel reads, bound as two buffers. */
struct sz_strings_tape_metal_t {

    /** The bytes of every string, back to back. */
    device uchar const *data;

    /** One offset per string and one past the last, 32 or 64 bits wide as @c layout says. */
    device uchar const *offsets;

    /** The layout as @c sz_strings_layout_t numbers it, never the accessor. */
    ulong layout;
};

/** Offset @p index of @p tape. */
inline ulong sz_strings_offset_metal_(sz_strings_tape_metal_t tape, ulong index) {
    device uint const *const offsets_u32 = (device uint const *)tape.offsets;
    device ulong const *const offsets_u64 = (device ulong const *)tape.offsets;
    return tape.layout == sz_strings_u64_tape_metal_k ? offsets_u64[index] : ulong(offsets_u32[index]);
}

/** The first byte of string @p index of @p tape. */
inline device uchar const *sz_strings_start_metal_(sz_strings_tape_metal_t tape, ulong index) {
    return tape.data + sz_strings_offset_metal_(tape, index);
}

/** The bytes string @p index of @p tape spans. */
inline ulong sz_strings_length_metal_(sz_strings_tape_metal_t tape, ulong index) {
    return sz_strings_offset_metal_(tape, index + 1) - sz_strings_offset_metal_(tape, index);
}

/** The kernel's own address of @p host, a host address inside the block bound at @p block, which
 *  the host knows as @p block_host. */
template <typename type_>
inline device type_ *sz_reach_metal_(device uchar *block, ulong block_host, ulong host) {
    return (device type_ *)sz_advance_bytes_metal_(block, host - block_host);
}

/**
 *  @brief The lanes of one simdgroup walking one value together, as @c sz_simt_group_t steps
 *      through a CUDA warp or a ROCm wavefront.
 *
 *  A shared walk calls it without naming the device. A kernel builds the record from its @c
 *  thread_index_in_simdgroup and @c threads_per_simdgroup, 32 on every Apple GPU, so after inlining
 *  every member folds to its instruction. Lane sets stay 32-bit, as @c sz_simt_group_t keeps them,
 *  and every lane of the simdgroup calls each member at once, as each one is a collective.
 */
struct sz_group_metal_t {

    /** Lanes in the group, which every walk derives its windows and scan bounds from. */
    uint lanes;

    /** This thread's lane within the group, from zero. */
    uint lane;

    /** Whether @p predicate holds on any lane of the group, read as nonzero, as
     *  @c sz_simt_group_t reads it. */
    bool any(int predicate) const { return simd_any(predicate != 0); }

    /** A bit per lane of the group where @p predicate holds. */
    uint ballot(int predicate) const { return uint(simd_vote::vote_t(simd_ballot(predicate != 0))); }

    /** The lowest lane @p predicate holds on, or @c lanes where it holds on none. */
    uint first(int predicate) const {
        uint const bits = ballot(predicate);
        return bits ? ctz(bits) : lanes;
    }

    /** How many lanes below this one @p predicate holds on. */
    uint below(int predicate) const { return popcount(ballot(predicate) & ((1u << lane) - 1u)); }

    /** @p value from lane @p source. */
    uint shuffle(uint value, uint source) const { return simd_shuffle(value, ushort(source)); }

    /** @p value from the lane @p distance below this one, a low lane keeping its own. */
    uint shuffle_up(uint value, uint distance) const { return simd_shuffle_up(value, ushort(distance)); }

    /** The sum of @p value over this lane and every lane below it. */
    uint prefix_sum(uint value) const { return simd_prefix_inclusive_sum(value); }

    /** The least of @p value over this lane and every lane below it, in shuffles, as MSL has no
     *  prefix minimum. */
    int prefix_min(int value) const {
        for (uint distance = 1; distance < lanes; distance *= 2) {
            int const other = simd_shuffle_up(value, ushort(distance));
            if (lane >= distance) value = min(value, other);
        }
        return value;
    }

    /** The sum of @p value over every lane of the group, in each of them, in halves as MSL shuffles
     *  32-bit words. */
    ulong sum(ulong value) const {
        for (uint distance = 1; distance < lanes; distance *= 2)
            value += as_type<ulong>(simd_shuffle_xor(as_type<uint2>(value), ushort(distance)));
        return value;
    }

    /** Orders the group's lanes and their memory at this point, and no lane outside the group. */
    void sync() const { simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); }
};

/**
 *  @brief The threadgroup's exclusive prefix sum of @p value, its own total left in @p total, as
 *      @c sz_block_scan_simt_ scans a block.
 *
 *  Each SIMD group of 32 lanes scans itself in 32-bit halves, as MSL's SIMD scans take no 64-bit
 *  values, one barrier publishes every group's total into @p shared, an entry per group, and each
 *  thread then adds the totals before its own; a trailing barrier frees @p shared. The threadgroup
 *  is @p threads, a whole number of SIMD groups, and @p lane is this thread's index in it. Sums
 *  wrap modulo 2^64, as unsigned ones do.
 */
inline ulong sz_block_scan_metal_(ulong value, threadgroup ulong *shared, thread ulong &total, uint lane,
                                  uint threads) {
    uint const group = lane / 32, groups = threads / 32;
    uint const low = uint(value);
    uint const low_prefix = simd_prefix_exclusive_sum(low);
    uint const carries = simd_prefix_exclusive_sum(uint(low_prefix + low < low_prefix));
    uint const high_prefix = simd_prefix_exclusive_sum(uint(value >> 32));
    ulong exclusive = (ulong(high_prefix + carries) << 32) | low_prefix, sum = 0;
    if (lane % 32 == 31) shared[group] = exclusive + value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint other = 0; other != groups; ++other) {
        ulong const other_total = shared[other];
        exclusive += other < group ? other_total : 0;
        sum += other_total;
    }
    total = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup); // ! The caller reuses `shared` for the next tile.
    return exclusive;
}

/** Decodes one well-formed rune, returning zero for an opaque malformed byte. */
inline uint sz_utf8_decode_rune_metal_(device uchar const *text, ulong length, ulong offset, thread uint &rune) {
    if (offset >= length) return 0;
    uint const lead = text[offset];
    if (lead < 0x80) {
        rune = lead;
        return 1;
    }
    if (lead < 0xC2 || lead > 0xF4) return 0;
    uint const needed = lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    if (length - offset < needed) return 0;
    uint const second = text[offset + 1];
    if ((second & 0xC0) != 0x80 || (lead == 0xE0 && second < 0xA0) || (lead == 0xED && second >= 0xA0) ||
        (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second >= 0x90))
        return 0;
    for (uint index = 2; index < needed; ++index)
        if ((text[offset + index] & 0xC0) != 0x80) return 0;
    if (needed == 2) rune = (lead & 0x1F) << 6 | (second & 0x3F);
    else if (needed == 3) rune = (lead & 0x0F) << 12 | (second & 0x3F) << 6 | (text[offset + 2] & 0x3F);
    else
        rune = (lead & 0x07) << 18 | (second & 0x3F) << 12 | (text[offset + 2] & 0x3F) << 6 | (text[offset + 3] & 0x3F);
    return needed;
}

/** The first place at or after @p position a serial walk over UTF-8 steps on, which is where both
 *  neighbours of a cut agree to split, as @c sz_chain_utf8_cut_simt_ finds it. */
inline ulong sz_chain_utf8_cut_metal_(device uchar const *text, ulong length, ulong position) {
    for (uint step = 0; step != 3 && position && position < length && (text[position] & 0xC0u) == 0x80u; ++step)
        ++position;
    return position;
}
