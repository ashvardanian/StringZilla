/**
 *  @file javascript/tape.h
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Reads the tape of a JavaScript @c Strings, for both the addon and WebAssembly.
 */
#ifndef STRINGZILLA_JAVASCRIPT_TAPE_H_
#define STRINGZILLA_JAVASCRIPT_TAPE_H_

#include "stringzilla/types.h" // `sz_strings_view_t`

/** Describes a tape of 32-bit or 64-bit @p offsets, or returns @c sz_unexpected_dimensions_k when
 *  they step back or leave the @p length bytes, as JavaScript may write them between calls. */
static inline sz_status_t strings_from_tape(sz_strings_view_t *strings, sz_cptr_t bytes, sz_size_t length,
                                            void const *offsets, sz_size_t count, sz_bool_t is_large) {
    strings->count = count;
    if (is_large) {
        strings->layout = sz_strings_u64_tape_k;
        strings->data.u64_tape.data = bytes, strings->data.u64_tape.offsets = (sz_u64_t const *)offsets;
    }
    else {
        strings->layout = sz_strings_u32_tape_k;
        strings->data.u32_tape.data = bytes, strings->data.u32_tape.offsets = (sz_u32_t const *)offsets;
    }
    sz_u32_t const *const u32_offsets = (sz_u32_t const *)offsets;
    sz_u64_t const *const u64_offsets = (sz_u64_t const *)offsets;
    sz_u64_t previous = 0;
    for (sz_size_t index = 0; index <= count; ++index) {
        sz_u64_t const offset = is_large ? u64_offsets[index] : u32_offsets[index];
        if (offset < previous || offset > length) return sz_unexpected_dimensions_k;
        previous = offset;
    }
    return sz_success_k;
}

/** Bytes of the longest text of a tape, all a CPU call needs, as a thread walks one at a time. */
static inline sz_size_t strings_longest(sz_strings_view_t const *strings) {
    sz_bool_t const is_large = strings->layout == sz_strings_u64_tape_k;
    sz_u32_t const *const u32_offsets = strings->data.u32_tape.offsets;
    sz_u64_t const *const u64_offsets = strings->data.u64_tape.offsets;
    sz_size_t longest = 0;
    for (sz_size_t index = 0; index != strings->count; ++index) {
        sz_size_t const length = is_large ? (sz_size_t)(u64_offsets[index + 1] - u64_offsets[index])
                                          : u32_offsets[index + 1] - u32_offsets[index];
        if (length > longest) longest = length;
    }
    return longest;
}

#endif // STRINGZILLA_JAVASCRIPT_TAPE_H_
