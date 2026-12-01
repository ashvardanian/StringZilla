/**
 *  @file include/stringzilla/find/powervsx.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief IBM Power VSX backend for find.
 *
 *  @sa c/stringzilla/find.h
 */
#ifndef STRINGZILLA_FIND_POWERVSX_H_
#define STRINGZILLA_FIND_POWERVSX_H_

#include "stringzilla/types.h"

#if STRINGZILLA_ARCH_PPC64_
#if STRINGZILLA_ARCH_PPC64_POWERVSX_

#include "stringzilla/find/serial.h"
#include "stringzilla/compare/powervsx.h" // `sz_equal_powervsx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/**
 *  @brief Equivalent of the x86 movemask for VSX: gathers the MSB of each of the 16 bytes into a
 *      16-bit mask where bit @c i reflects byte @c i, the lowest-addressed byte landing in bit 0.
 *
 *  Implemented with @c vec_vbpermq, which bit-gathers from a source vector using the supplied
 *  big-endian bit indices. On little-endian targets the gathered bits land in element <tt>[1]</tt>.
 *  The indices <tt>(15 - i) * 8</tt> select the MSB (bit 7) of byte @c i, yielding an SSE-like ordering.
 *
 *  @param[in] cmp_u8x16 A comparison result vector, 0xFF where matched, else 0x00.
 *  @return 64-bit value with low 16 bits forming the movemask.
 */
STRINGZILLA_INLINE sz_u64_t sz_movemask_powervsx_(__vector unsigned char cmp_u8x16) {
    __vector unsigned char const indices_u8x16 = {120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 0};
    __vector unsigned long long const gathered_u64x2 = (__vector unsigned long long)vec_vbpermq(cmp_u8x16,
                                                                                                indices_u8x16);
#if STRINGZILLA_ARCH_BIG_ENDIAN_
    return (sz_u64_t)gathered_u64x2[0] & 0xFFFFull;
#else
    return (sz_u64_t)gathered_u64x2[1] & 0xFFFFull;
#endif
}

STRINGZILLA_INLINE sz_cptr_t sz_find_byte_powervsx_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle) {
    __vector unsigned char needle_u8x16 = vec_splats(*(unsigned char const *)needle);
    while (haystack_length >= 16) {
        __vector unsigned char haystack_u8x16 = vec_xl(0, (unsigned char const *)haystack);
        unsigned int match_index = vec_first_match_index(haystack_u8x16, needle_u8x16);
        if (match_index != 16) return haystack + match_index;
        haystack += 16, haystack_length -= 16;
    }
    // `lxvl` zeroes the lanes past the tail, which may match a zero needle, so only earlier count.
    unsigned int match_index = vec_first_match_index(vec_xl_len((unsigned char *)haystack, haystack_length),
                                                     needle_u8x16);
    return match_index < haystack_length ? haystack + match_index : STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_TARGET_POWERVSX

#if STRINGZILLA_FAMILY_FIND
STRINGZILLA_API sz_status_t sz_find_byte_powervsx(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                                  sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_find_byte_powervsx_(haystack, haystack_length, needle);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

STRINGZILLA_INLINE sz_cptr_t sz_rfind_byte_powervsx_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle) {
    __vector unsigned char needle_u8x16 = vec_splats(*(unsigned char const *)needle);
    while (haystack_length >= 16) {
        __vector unsigned char haystack_u8x16 = vec_xl(0, (unsigned char const *)(haystack + haystack_length - 16));
        // Reversing the window turns the last match into the first one.
        unsigned int match_index = vec_first_match_index(vec_reve(haystack_u8x16), needle_u8x16);
        if (match_index != 16) return haystack + haystack_length - 1 - match_index;
        haystack_length -= 16;
    }
    __vector unsigned char haystack_u8x16 = vec_xl_len((unsigned char *)haystack, haystack_length);
    sz_u64_t matches = sz_movemask_powervsx_((__vector unsigned char)vec_cmpeq(haystack_u8x16, needle_u8x16)) &
                       sz_u64_mask_until_serial_(haystack_length);
    return matches ? haystack + (63 - sz_u64_clz(matches)) : STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_FAMILY_FIND
STRINGZILLA_API sz_status_t sz_rfind_byte_powervsx(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                                   sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_rfind_byte_powervsx_(haystack, haystack_length, needle);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

STRINGZILLA_INLINE sz_cptr_t sz_find_powervsx_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                               sz_size_t needle_length) {

    // Empty needle matches at the start, like `strstr`.
    if (!needle_length) return haystack;
    if (haystack_length < needle_length) return STRINGZILLA_NULL_CHAR;
    if (needle_length == 1) return sz_find_byte_powervsx_(haystack, haystack_length, needle);

    // Pick the parts of the needle that are worth comparing (first, middle, last).
    sz_size_t offset_first, offset_mid, offset_last;
    sz_locate_needle_anomalies_(needle, needle_length, &offset_first, &offset_mid, &offset_last);

    __vector unsigned char needle_first_u8x16 = vec_splats(*(unsigned char const *)&needle[offset_first]);
    __vector unsigned char needle_mid_u8x16 = vec_splats(*(unsigned char const *)&needle[offset_mid]);
    __vector unsigned char needle_last_u8x16 = vec_splats(*(unsigned char const *)&needle[offset_last]);

    __vector unsigned char const zero_u8x16 = vec_splats((unsigned char)0);

    // Unroll two 16-byte blocks per iteration. A single OR-reduced gate skips both blocks at once
    // on the common no-match path, halving the movemask + ctz bookkeeping over dense haystacks.
    while (haystack_length >= needle_length + 32) {
        __vector unsigned char comparison_low_u8x16 = vec_and( //
            vec_and((__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(haystack + offset_first)),
                                                      needle_first_u8x16),
                    (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(haystack + offset_mid)),
                                                      needle_mid_u8x16)),
            (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(haystack + offset_last)),
                                              needle_last_u8x16));
        __vector unsigned char comparison_high_u8x16 = vec_and( //
            vec_and((__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(haystack + 16 + offset_first)),
                                                      needle_first_u8x16),
                    (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(haystack + 16 + offset_mid)),
                                                      needle_mid_u8x16)),
            (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(haystack + 16 + offset_last)),
                                              needle_last_u8x16));
        // Cheap "any match across either block?" gate before locating exact offsets.
        if (!vec_all_eq(vec_or(comparison_low_u8x16, comparison_high_u8x16), zero_u8x16)) {
            sz_u64_t matches = sz_movemask_powervsx_(comparison_low_u8x16);
            while (matches) {
                int potential_offset = sz_u64_ctz(matches);
                if (sz_equal_powervsx_(haystack + potential_offset, needle, needle_length))
                    return haystack + potential_offset;
                matches &= matches - 1;
            }
            matches = sz_movemask_powervsx_(comparison_high_u8x16);
            while (matches) {
                int potential_offset = sz_u64_ctz(matches);
                if (sz_equal_powervsx_(haystack + 16 + potential_offset, needle, needle_length))
                    return haystack + 16 + potential_offset;
                matches &= matches - 1;
            }
        }
        haystack += 32, haystack_length -= 32;
    }

    for (; haystack_length >= needle_length + 16; haystack += 16, haystack_length -= 16) {
        __vector unsigned char haystack_first_u8x16 = vec_xl(0, (unsigned char const *)(haystack + offset_first));
        __vector unsigned char haystack_mid_u8x16 = vec_xl(0, (unsigned char const *)(haystack + offset_mid));
        __vector unsigned char haystack_last_u8x16 = vec_xl(0, (unsigned char const *)(haystack + offset_last));
        __vector unsigned char cmp_u8x16 = vec_and( //
            vec_and((__vector unsigned char)vec_cmpeq(haystack_first_u8x16, needle_first_u8x16),
                    (__vector unsigned char)vec_cmpeq(haystack_mid_u8x16, needle_mid_u8x16)),
            (__vector unsigned char)vec_cmpeq(haystack_last_u8x16, needle_last_u8x16));
        sz_u64_t matches = sz_movemask_powervsx_(cmp_u8x16);
        while (matches) {
            int potential_offset = sz_u64_ctz(matches);
            if (sz_equal_powervsx_(haystack + potential_offset, needle, needle_length))
                return haystack + potential_offset;
            matches &= matches - 1;
        }
    }

    // Fewer than 16 starts remain, and each probe's `lxvl` reads exactly the bytes they cover.
    sz_size_t const starts_count = haystack_length - needle_length + 1;
    __vector unsigned char haystack_first_u8x16 = vec_xl_len((unsigned char *)(haystack + offset_first), starts_count);
    __vector unsigned char haystack_mid_u8x16 = vec_xl_len((unsigned char *)(haystack + offset_mid), starts_count);
    __vector unsigned char haystack_last_u8x16 = vec_xl_len((unsigned char *)(haystack + offset_last), starts_count);
    __vector unsigned char cmp_u8x16 = vec_and( //
        vec_and((__vector unsigned char)vec_cmpeq(haystack_first_u8x16, needle_first_u8x16),
                (__vector unsigned char)vec_cmpeq(haystack_mid_u8x16, needle_mid_u8x16)),
        (__vector unsigned char)vec_cmpeq(haystack_last_u8x16, needle_last_u8x16));
    sz_u64_t matches = sz_movemask_powervsx_(cmp_u8x16) & sz_u64_mask_until_serial_(starts_count);
    while (matches) {
        int potential_offset = sz_u64_ctz(matches);
        if (sz_equal_powervsx_(haystack + potential_offset, needle, needle_length)) return haystack + potential_offset;
        matches &= matches - 1;
    }
    return STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_FAMILY_FIND
STRINGZILLA_API sz_status_t sz_find_powervsx(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                             sz_size_t needle_length, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_find_powervsx_(haystack, haystack_length, needle, needle_length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

STRINGZILLA_INLINE sz_cptr_t sz_rfind_powervsx_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                                sz_size_t needle_length) {

    // Empty needle matches at the end.
    if (!needle_length) return haystack + haystack_length;
    if (haystack_length < needle_length) return STRINGZILLA_NULL_CHAR;
    if (needle_length == 1) return sz_rfind_byte_powervsx_(haystack, haystack_length, needle);

    sz_size_t offset_first, offset_mid, offset_last;
    sz_locate_needle_anomalies_(needle, needle_length, &offset_first, &offset_mid, &offset_last);

    __vector unsigned char needle_first_u8x16 = vec_splats(*(unsigned char const *)&needle[offset_first]);
    __vector unsigned char needle_mid_u8x16 = vec_splats(*(unsigned char const *)&needle[offset_mid]);
    __vector unsigned char needle_last_u8x16 = vec_splats(*(unsigned char const *)&needle[offset_last]);

    __vector unsigned char const zero_u8x16 = vec_splats((unsigned char)0);

    // Unroll two 16-byte windows per iteration, scanning the higher (right-most) window first so the
    // first match found is still the right-most. One OR-reduced gate skips both windows at once.
    while (haystack_length >= needle_length + 32) {
        sz_cptr_t cursor_hi = haystack + haystack_length - needle_length - 16 + 1;
        sz_cptr_t cursor_lo = cursor_hi - 16;
        __vector unsigned char comparison_high_u8x16 = vec_and( //
            vec_and((__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(cursor_hi + offset_first)),
                                                      needle_first_u8x16),
                    (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(cursor_hi + offset_mid)),
                                                      needle_mid_u8x16)),
            (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(cursor_hi + offset_last)),
                                              needle_last_u8x16));
        __vector unsigned char comparison_low_u8x16 = vec_and( //
            vec_and((__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(cursor_lo + offset_first)),
                                                      needle_first_u8x16),
                    (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(cursor_lo + offset_mid)),
                                                      needle_mid_u8x16)),
            (__vector unsigned char)vec_cmpeq(vec_xl(0, (unsigned char const *)(cursor_lo + offset_last)),
                                              needle_last_u8x16));
        if (!vec_all_eq(vec_or(comparison_high_u8x16, comparison_low_u8x16), zero_u8x16)) {
            sz_u64_t matches = sz_movemask_powervsx_(comparison_high_u8x16);
            while (matches) {
                int potential_offset = (int)(sz_u64_clz(matches) - 48);
                if (sz_equal_powervsx_(haystack + haystack_length - needle_length - potential_offset, needle,
                                       needle_length))
                    return haystack + haystack_length - needle_length - potential_offset;
                matches &= ~(1ull << (15 - potential_offset));
            }
            matches = sz_movemask_powervsx_(comparison_low_u8x16);
            while (matches) {
                int potential_offset = (int)(sz_u64_clz(matches) - 48) + 16;
                if (sz_equal_powervsx_(haystack + haystack_length - needle_length - potential_offset, needle,
                                       needle_length))
                    return haystack + haystack_length - needle_length - potential_offset;
                matches &= ~(1ull << (31 - potential_offset));
            }
        }
        haystack_length -= 32;
    }

    for (; haystack_length >= needle_length + 16; haystack_length -= 16) {
        sz_cptr_t haystack_cursor = haystack + haystack_length - needle_length - 16 + 1;
        __vector unsigned char haystack_first_u8x16 = vec_xl(0,
                                                             (unsigned char const *)(haystack_cursor + offset_first));
        __vector unsigned char haystack_mid_u8x16 = vec_xl(0, (unsigned char const *)(haystack_cursor + offset_mid));
        __vector unsigned char haystack_last_u8x16 = vec_xl(0, (unsigned char const *)(haystack_cursor + offset_last));
        __vector unsigned char cmp_u8x16 = vec_and( //
            vec_and((__vector unsigned char)vec_cmpeq(haystack_first_u8x16, needle_first_u8x16),
                    (__vector unsigned char)vec_cmpeq(haystack_mid_u8x16, needle_mid_u8x16)),
            (__vector unsigned char)vec_cmpeq(haystack_last_u8x16, needle_last_u8x16));
        sz_u64_t matches = sz_movemask_powervsx_(cmp_u8x16);
        while (matches) {
            // Highest set bit within the low 16 bits is the right-most candidate.
            int potential_offset = (int)(sz_u64_clz(matches) - 48);
            if (sz_equal_powervsx_(haystack + haystack_length - needle_length - potential_offset, needle,
                                   needle_length))
                return haystack + haystack_length - needle_length - potential_offset;
            matches &= ~(1ull << (15 - potential_offset));
        }
    }

    // Under 16 starts remain at the front, so each `lxvl` probe reads just the bytes they cover.
    sz_size_t const starts_count = haystack_length - needle_length + 1;
    __vector unsigned char haystack_first_u8x16 = vec_xl_len((unsigned char *)(haystack + offset_first), starts_count);
    __vector unsigned char haystack_mid_u8x16 = vec_xl_len((unsigned char *)(haystack + offset_mid), starts_count);
    __vector unsigned char haystack_last_u8x16 = vec_xl_len((unsigned char *)(haystack + offset_last), starts_count);
    __vector unsigned char cmp_u8x16 = vec_and( //
        vec_and((__vector unsigned char)vec_cmpeq(haystack_first_u8x16, needle_first_u8x16),
                (__vector unsigned char)vec_cmpeq(haystack_mid_u8x16, needle_mid_u8x16)),
        (__vector unsigned char)vec_cmpeq(haystack_last_u8x16, needle_last_u8x16));
    sz_u64_t matches = sz_movemask_powervsx_(cmp_u8x16) & sz_u64_mask_until_serial_(starts_count);
    while (matches) {
        int potential_offset = (int)(63 - sz_u64_clz(matches));
        if (sz_equal_powervsx_(haystack + potential_offset, needle, needle_length)) return haystack + potential_offset;
        matches &= ~(1ull << potential_offset);
    }
    return STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_FAMILY_FIND
STRINGZILLA_API sz_status_t sz_rfind_powervsx(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                              sz_size_t needle_length, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_rfind_powervsx_(haystack, haystack_length, needle, needle_length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

/**
 *  @brief Loads one 16-byte half of a @c sz_byteset_t for its one-bit-per-byte-value lookup.
 *
 *  @c sz_byteset_add_u8 sets one bit per byte value inside native-endian 64-bit words, so the
 *  byte-wise view only holds on little-endian, and big-endian targets byte-reverse each word once
 *  before the loop starts.
 */
STRINGZILLA_INLINE __vector unsigned char sz_byteset_load_powervsx_(sz_u8_t const *set_bytes) {
    __vector unsigned char set_u8x16 = vec_xl(0, (unsigned char const *)set_bytes);
#if STRINGZILLA_ARCH_BIG_ENDIAN_
    set_u8x16 = (__vector unsigned char)vec_revb((__vector unsigned long long)set_u8x16);
#endif
    return set_u8x16;
}

/** Lanes of @p haystack_u8x16 whose byte is in the set come out non-zero, the rest zero. */
STRINGZILLA_INLINE __vector unsigned char sz_byteset_members_powervsx_(__vector unsigned char haystack_u8x16,
                                                                       __vector unsigned char set_low_u8x16,
                                                                       __vector unsigned char set_high_u8x16) {
    __vector unsigned char byte_index_u8x16 = vec_sr(haystack_u8x16,
                                                     vec_splats((unsigned char)3)); // c >> 3, in [0,32)
    __vector unsigned char bit_position_u8x16 = vec_and(haystack_u8x16, vec_splats((unsigned char)7));
    __vector unsigned char byte_mask_u8x16 = vec_sl(vec_splats((unsigned char)1), bit_position_u8x16);
    // `vec_perm` with two distinct registers indexes the full 32-byte set using the low 5 bits.
    __vector unsigned char looked_up_u8x16 = vec_perm(set_low_u8x16, set_high_u8x16, byte_index_u8x16);
    return vec_and(looked_up_u8x16, byte_mask_u8x16);
}

STRINGZILLA_INLINE sz_cptr_t sz_find_byteset_powervsx_(sz_cptr_t haystack, sz_size_t haystack_length,
                                                       sz_byteset_t const *set) {
    // Two halves of the 256-bit set, each 16 bytes, covering byte indices [0,16) and [16,32).
    __vector unsigned char set_low_u8x16 = sz_byteset_load_powervsx_(&set->_u8s[0]);
    __vector unsigned char set_high_u8x16 = sz_byteset_load_powervsx_(&set->_u8s[16]);
    __vector unsigned char const zero_u8x16 = vec_splats((unsigned char)0);

    for (; haystack_length >= 16; haystack += 16, haystack_length -= 16) {
        __vector unsigned char haystack_u8x16 = vec_xl(0, (unsigned char const *)haystack);
        __vector unsigned char members_u8x16 = sz_byteset_members_powervsx_(haystack_u8x16, set_low_u8x16,
                                                                            set_high_u8x16);
        unsigned int match_index = vec_first_mismatch_index(members_u8x16, zero_u8x16);
        if (match_index != 16) return haystack + match_index;
    }

    // `lxvl` zeroes lanes past the tail, and byte zero may be in the set, so only earlier count.
    __vector unsigned char haystack_u8x16 = vec_xl_len((unsigned char *)haystack, haystack_length);
    __vector unsigned char members_u8x16 = sz_byteset_members_powervsx_(haystack_u8x16, set_low_u8x16, set_high_u8x16);
    unsigned int match_index = vec_first_mismatch_index(members_u8x16, zero_u8x16);
    return match_index < haystack_length ? haystack + match_index : STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_FAMILY_FIND
STRINGZILLA_API sz_status_t sz_find_byteset_powervsx(sz_cptr_t haystack, sz_size_t haystack_length,
                                                     sz_byteset_t const *set, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_find_byteset_powervsx_(haystack, haystack_length, set);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

STRINGZILLA_INLINE sz_cptr_t sz_rfind_byteset_powervsx_(sz_cptr_t haystack, sz_size_t haystack_length,
                                                        sz_byteset_t const *set) {
    __vector unsigned char set_low_u8x16 = sz_byteset_load_powervsx_(&set->_u8s[0]);
    __vector unsigned char set_high_u8x16 = sz_byteset_load_powervsx_(&set->_u8s[16]);
    __vector unsigned char const zero_u8x16 = vec_splats((unsigned char)0);

    for (; haystack_length >= 16; haystack_length -= 16) {
        __vector unsigned char haystack_u8x16 = vec_xl(0, (unsigned char const *)(haystack + haystack_length - 16));
        __vector unsigned char members_u8x16 = sz_byteset_members_powervsx_(haystack_u8x16, set_low_u8x16,
                                                                            set_high_u8x16);
        // Reversing the window turns the last member into the first one.
        unsigned int match_index = vec_first_mismatch_index(vec_reve(members_u8x16), zero_u8x16);
        if (match_index != 16) return haystack + haystack_length - 1 - match_index;
    }

    __vector unsigned char haystack_u8x16 = vec_xl_len((unsigned char *)haystack, haystack_length);
    __vector unsigned char matched_u8x16 = (__vector unsigned char)vec_cmpne(
        sz_byteset_members_powervsx_(haystack_u8x16, set_low_u8x16, set_high_u8x16), zero_u8x16);
    sz_u64_t matches = sz_movemask_powervsx_(matched_u8x16) & sz_u64_mask_until_serial_(haystack_length);
    return matches ? haystack + (63 - sz_u64_clz(matches)) : STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_FAMILY_FIND
STRINGZILLA_API sz_status_t sz_rfind_byteset_powervsx(sz_cptr_t haystack, sz_size_t haystack_length,
                                                      sz_byteset_t const *set, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_rfind_byteset_powervsx_(haystack, haystack_length, set);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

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

#endif // STRINGZILLA_FIND_POWERVSX_H_
