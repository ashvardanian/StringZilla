/**
 *  @file include/stringzilla/sort/sve.h
 *  @author Ash Vardanian
 *  @date March 9, 2025
 *  @brief SVE (Arm) backend for sorting string collections.
 *
 *  @sa c/stringzilla/sort.h
 */
#ifndef STRINGZILLA_SORT_SVE_H_
#define STRINGZILLA_SORT_SVE_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ARM64_
#if STRINGZILLA_ARCH_ARM64_SVE_

#include "stringzilla/sort/serial.h" // `sz_sort_window_t`
#include "stringzilla/sort/neon.h"   // `sz_sort_uncased_order_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("+sve"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+sve")
#endif

/**
 *  @brief The most important part of the QuickSort algorithm partitioning the elements
 *      around the pivot.
 *  @note Unlike the serial algorithm, uses compressed stores to filter and move the elements
 *      around the pivot.
 *  @sa Identical to @b Skylake implementation, but uses variable length SVE registers.
 *
 *  @param[in,out] initial_pgrams Source pgram array; updated in place after copy-back.
 *  @param[in,out] initial_order Corresponding order array; updated in place after copy-back.
 *  @param[out] partitioned_pgrams Temporary output buffer for the three-way partitioned pgrams.
 *  @param[out] partitioned_order Temporary output buffer for the corresponding order entries.
 *  @param[in] start_in_strings First index (inclusive) of the range to partition.
 *  @param[in] end_in_strings One-past-the-last index of the range to partition.
 *  @param[out] first_pivot_offset Receives the index of the first element equal to the pivot.
 *  @param[out] last_pivot_offset Receives the index of the last element equal to the pivot.
 */
STRINGZILLA_INLINE void sz_sort_3way_partition_sve_(sz_pgram_t *const initial_pgrams, sz_size_t *const initial_order,
                                                    sz_pgram_t *const partitioned_pgrams,
                                                    sz_size_t *const partitioned_order,
                                                    sz_size_t const start_in_strings, sz_size_t const end_in_strings,
                                                    sz_size_t *const first_pivot_offset,
                                                    sz_size_t *const last_pivot_offset) {
    sz_size_t const count = end_in_strings - start_in_strings;

    // Use `svcntd()` to obtain the number of 64-bit elements in one SVE vector.
    sz_size_t const pgrams_per_vector = svcntd();

    // Choose the pivot with Sedgewick's method.
    sz_pgram_t const *pivot_pgram_ptr = sz_strings_partitioning_pivot_(initial_pgrams + start_in_strings, count);
    sz_pgram_t const pivot_pgram = *pivot_pgram_ptr;
    svuint64_t pivot_u64x = svdup_n_u64(pivot_pgram);

    // Count elements smaller and greater than the pivot.
    sz_size_t count_smaller = 0, count_greater = 0;
    for (sz_size_t block_index = start_in_strings; block_index < end_in_strings; block_index += pgrams_per_vector) {
        svbool_t load_mask_b64x = svwhilelt_b64((sz_u64_t)block_index, (sz_u64_t)end_in_strings);
        svuint64_t pgrams_u64x = svld1_u64(load_mask_b64x, (sz_u64_t const *)(initial_pgrams + block_index));
        svbool_t smaller_b64x = svcmplt_u64(load_mask_b64x, pgrams_u64x, pivot_u64x);
        svbool_t greater_b64x = svcmpgt_u64(load_mask_b64x, pgrams_u64x, pivot_u64x);
        count_smaller = svqincp_n_u64_b64(count_smaller, smaller_b64x); // Smarter than `svcntp_b64`
        count_greater = svqincp_n_u64_b64(count_greater, greater_b64x); // Smarter than `svcntp_b64`
    }

    sz_size_t const count_equal = count - count_smaller - count_greater;
    sz_assert_(count_equal >= 1 && "The pivot must be present in the collection.");
    sz_assert_(count_smaller + count_equal + count_greater == count && "The partitioning must be exhaustive.");

    // Set offsets for each partition.
    sz_size_t smaller_offset = start_in_strings;
    sz_size_t equal_offset = start_in_strings + count_smaller;
    sz_size_t greater_offset = start_in_strings + count_smaller + count_equal;

    // Partition elements into three segments.
    for (sz_size_t block_index = start_in_strings; block_index < end_in_strings; block_index += pgrams_per_vector) {
        svbool_t load_mask_b64x = svwhilelt_b64((sz_u64_t)block_index, (sz_u64_t)end_in_strings);
        svuint64_t pgrams_u64x = svld1_u64(load_mask_b64x, (sz_u64_t const *)(initial_pgrams + block_index));
        svuint64_t order_u64x = svld1_u64(load_mask_b64x, (sz_u64_t const *)(initial_order + block_index));

        svbool_t smaller_b64x = svcmplt_u64(load_mask_b64x, pgrams_u64x, pivot_u64x);
        svbool_t greater_b64x = svcmpgt_u64(load_mask_b64x, pgrams_u64x, pivot_u64x);
        // The equal lanes are the active lanes that are neither smaller nor greater, so a zeroing NOR governed
        // by the load mask derives them without a third compare (inactive lanes stay false).
        svbool_t equal_b64x = svnor_b_z(load_mask_b64x, smaller_b64x, greater_b64x);

        // Compress the elements that satisfy the predicate and store them contiguously. A store masked to a
        // zero count writes nothing, so no per-segment branch guards the stores.
        sz_size_t block_count_smaller = svcntp_b64(smaller_b64x, smaller_b64x);
        sz_size_t block_count_equal = svcntp_b64(equal_b64x, equal_b64x);
        sz_size_t block_count_greater = svcntp_b64(greater_b64x, greater_b64x);

        svuint64_t comp_smaller_pgrams_u64x = svcompact_u64(smaller_b64x, pgrams_u64x);
        svuint64_t comp_smaller_order_u64x = svcompact_u64(smaller_b64x, order_u64x);
        svbool_t smaller_store_mask_b64x = svwhilelt_b64((sz_u64_t)0, (sz_u64_t)block_count_smaller);
        svst1_u64(smaller_store_mask_b64x, (sz_u64_t *)(partitioned_pgrams + smaller_offset), comp_smaller_pgrams_u64x);
        svst1_u64(smaller_store_mask_b64x, (sz_u64_t *)(partitioned_order + smaller_offset), comp_smaller_order_u64x);
        smaller_offset += block_count_smaller;

        svuint64_t comp_equal_pgrams_u64x = svcompact_u64(equal_b64x, pgrams_u64x);
        svuint64_t comp_equal_order_u64x = svcompact_u64(equal_b64x, order_u64x);
        svbool_t equal_store_mask_b64x = svwhilelt_b64((sz_u64_t)0, (sz_u64_t)block_count_equal);
        svst1_u64(equal_store_mask_b64x, (sz_u64_t *)(partitioned_pgrams + equal_offset), comp_equal_pgrams_u64x);
        svst1_u64(equal_store_mask_b64x, (sz_u64_t *)(partitioned_order + equal_offset), comp_equal_order_u64x);
        equal_offset += block_count_equal;

        svuint64_t comp_greater_pgrams_u64x = svcompact_u64(greater_b64x, pgrams_u64x);
        svuint64_t comp_greater_order_u64x = svcompact_u64(greater_b64x, order_u64x);
        svbool_t greater_store_mask_b64x = svwhilelt_b64((sz_u64_t)0, (sz_u64_t)block_count_greater);
        svst1_u64(greater_store_mask_b64x, (sz_u64_t *)(partitioned_pgrams + greater_offset), comp_greater_pgrams_u64x);
        svst1_u64(greater_store_mask_b64x, (sz_u64_t *)(partitioned_order + greater_offset), comp_greater_order_u64x);
        greater_offset += block_count_greater;
    }

    // Copy back.
    memcpy(initial_pgrams + start_in_strings, partitioned_pgrams + start_in_strings, count * sizeof(sz_pgram_t));
    memcpy(initial_order + start_in_strings, partitioned_order + start_in_strings, count * sizeof(sz_size_t));

    // Return the offsets of the equal elements.
    *first_pivot_offset = start_in_strings + count_smaller;
    *last_pivot_offset = start_in_strings + count_smaller + count_equal - 1;
}

/**
 *  @brief Recursive Quick-Sort implementation backing both the @c sz_sort_order_sve and
 *      @c sz_sort_pgrams_sve_, and using the @c sz_sort_3way_partition_sve_ under the hood.
 *  @sa Identical to @b Skylake implementation, but uses variable length SVE registers.
 *
 *  @param[in,out] initial_pgrams Pgram array to sort in place.
 *  @param[in,out] initial_order Corresponding order array, permuted in sync with @p initial_pgrams.
 *  @param[out] temporary_pgrams Scratch buffer of the same size as @p initial_pgrams,
 *      used during partitioning.
 *  @param[out] temporary_order Scratch buffer of the same size as @p initial_order,
 *      used during partitioning.
 *  @param[in] start_in_strings First index (inclusive) of the range to sort.
 *  @param[in] end_in_strings One-past-the-last index of the range to sort.
 */
STRINGZILLA_OUTLINED void sz_sort_quicksort_pgrams_sve_(sz_pgram_t *initial_pgrams, sz_size_t *initial_order,
                                                        sz_pgram_t *temporary_pgrams, sz_size_t *temporary_order,
                                                        sz_size_t const start_in_strings,
                                                        sz_size_t const end_in_strings, sz_size_t const top_count) {
    sz_size_t const count = end_in_strings - start_in_strings;
    sz_size_t const pgrams_per_vector = svcntd();
    if (count <= pgrams_per_vector) {
        // For very small arrays use a simple insertion sort.
        sz_sort_pgrams_insertion_(initial_pgrams + start_in_strings, count, initial_order + start_in_strings);
        return;
    }

    sz_size_t first_pivot_index, last_pivot_index;
    sz_sort_3way_partition_sve_(initial_pgrams, initial_order, temporary_pgrams, temporary_order, start_in_strings,
                                end_in_strings, &first_pivot_index, &last_pivot_index);

    if (start_in_strings + 1 < first_pivot_index)
        sz_sort_quicksort_pgrams_sve_(initial_pgrams, initial_order, temporary_pgrams, temporary_order,
                                      start_in_strings, first_pivot_index, top_count);
    if (last_pivot_index + 2 < end_in_strings && (top_count == 0 || last_pivot_index + 1 < top_count))
        sz_sort_quicksort_pgrams_sve_(initial_pgrams, initial_order, temporary_pgrams, temporary_order,
                                      last_pivot_index + 1, end_in_strings, top_count);
}

STRINGZILLA_INLINE sz_status_t sz_sort_pgrams_sve_(sz_pgram_t *pgrams, sz_size_t count, sz_allocator_t *allocator,
                                                   sz_size_t *order) {
    // Initialize the order with 0,1,2,...
    for (sz_size_t pgram_index = 0; pgram_index != count; ++pgram_index) order[pgram_index] = pgram_index;
    if (count < 2) return sz_success_k;

    sz_allocator_t global_alloc;
    if (!allocator) {
        sz_status_t const status = sz_allocator_init_heap(&global_alloc);
        if (status != sz_success_k) return status;
        allocator = &global_alloc;
    }

    // Allocate temporary memory for partitioning.
    sz_size_t memory_usage = sizeof(sz_pgram_t) * count + sizeof(sz_size_t) * count;
    sz_pgram_t *temporary_pgrams = (sz_pgram_t *)allocator->allocate(memory_usage, allocator->handle, STRINGZILLA_NULL);
    sz_size_t *temporary_order = (sz_size_t *)(temporary_pgrams + count);
    if (!temporary_pgrams) return sz_bad_alloc_k;

    sz_sort_quicksort_pgrams_sve_(pgrams, order, temporary_pgrams, temporary_order, 0, count, 0);

    allocator->free(temporary_pgrams, memory_usage, allocator->handle, STRINGZILLA_NULL);
    return sz_success_k;
}

/**
 *  @brief Quick-Sort adaptation for strings, processing them a few N-grams at a time.
 *
 *  Combines @c sz_sort_export_byte_window_serial_ with @c sz_sort_quicksort_pgrams_sve_,
 *  then walks every group of equal pgrams one window deeper.
 *
 *  Identical to the @b Skylake implementation, but uses variable length SVE registers.
 *
 *  @param[in] strings The collection of strings to sort.
 *  @param[in,out] global_pgrams Working pgram array, length at least @c strings->count.
 *  @param[in,out] global_order Current permutation array, updated in place.
 *  @param[out] temporary_pgrams Scratch buffer of the same size as @p global_pgrams.
 *  @param[out] temporary_order Scratch buffer of the same size as @p global_order.
 *  @param[in] start_in_strings First index (inclusive) of the range to process.
 *  @param[in] end_in_strings One-past-the-last index of the range to process.
 *  @param[in] start_character Byte offset into each string for the current pgram window.
 *  @param[in] top_count Global top-K cut-off forwarded to the partitioner; 0 fully sorts the range.
 *  @param[in] reverse Whether to export complemented keys for descending order.
 *  @param[in,out] frames Scratch stack of <tt>end_in_strings - start_in_strings</tt> pending windows.
 */
STRINGZILLA_OUTLINED void sz_sort_byte_windows_sve_(sz_strings_view_t const *const strings,
                                                    sz_pgram_t *const global_pgrams, sz_size_t *const global_order,
                                                    sz_pgram_t *const temporary_pgrams,
                                                    sz_size_t *const temporary_order, sz_size_t const start_in_strings,
                                                    sz_size_t const end_in_strings, sz_size_t const start_character,
                                                    sz_size_t const top_count, sz_bool_t const reverse,
                                                    sz_sort_window_t *const frames) {

    sz_size_t const pgram_capacity = sizeof(sz_pgram_t) - 1;
    // Export and sort each window, then queue every group of identical pgrams one window deeper.
    sz_size_t frames_count = 1;
    frames[0].start = start_in_strings, frames[0].end = end_in_strings, frames[0].start_character = start_character;
    while (frames_count) {
        sz_sort_window_t const window = frames[--frames_count];
        sz_sort_export_byte_window_serial_(strings, global_pgrams, global_order, window.start, window.end,
                                           window.start_character, reverse);
        sz_sort_quicksort_pgrams_sve_(global_pgrams, global_order, temporary_pgrams, temporary_order, window.start,
                                      window.end, top_count);

        sz_size_t nested_start = window.start;
        sz_size_t nested_end = window.start;
        while (nested_end != window.end) {
            // Everything from `top_count` onwards needs no ordering, as the wanted elements lead.
            if (top_count != 0 && nested_start >= top_count) break;

            sz_pgram_t current_pgram = global_pgrams[nested_start];
            while (nested_end != window.end && current_pgram == global_pgrams[nested_end]) ++nested_end;

            // The packed length byte lives in the low byte after the byte-reversal; under `reverse`
            // the whole key was complemented, so we complement back before reading it.
            sz_pgram_t const length_source = reverse ? ~current_pgram : current_pgram;
            sz_cptr_t const length_str = (sz_cptr_t)&length_source;
#if !STRINGZILLA_ARCH_BIG_ENDIAN_
            sz_size_t current_pgram_length = (sz_size_t)(sz_u8_t)length_str[0]; //! The byte order was swapped
#else
            sz_size_t current_pgram_length = (sz_size_t)(sz_u8_t)length_str[pgram_capacity]; //! No swaps on big-endian
#endif
            int has_multiple_strings = nested_end - nested_start > 1;
            int has_more_characters_in_each = current_pgram_length == pgram_capacity;
            if (has_multiple_strings && has_more_characters_in_each) {
                sz_sort_window_t const nested = {nested_start, nested_end, window.start_character + pgram_capacity};
                frames[frames_count++] = nested;
            }
            else if (has_multiple_strings)
                // Terminal run of byte-identical strings: restore stable order by original index.
                sz_order_indices_ascending_(global_order + nested_start, nested_end - nested_start);
            nested_start = nested_end;
        }
    }
}

/** Uncased twin of @c sz_sort_byte_windows_sve_: the folded code-point export stays scalar and
 *  shared with the serial backend, while the pgrams it produces are sorted with the SVE partition,
 *  which is where SVE beats the fully serial uncased path. */
STRINGZILLA_OUTLINED void sz_sort_casefold_windows_sve_(
    sz_strings_view_t const *const strings, sz_pgram_t *const global_pgrams, sz_size_t *const global_order,
    sz_pgram_t *const temporary_pgrams, sz_size_t *const temporary_order, sz_size_t const start_in_strings,
    sz_size_t const end_in_strings, sz_size_t const folded_skip_count, sz_size_t const top_count,
    sz_bool_t const reverse, sz_sort_window_t *const frames) {

    // A window's lowest 21-bit field is non-zero only when it was filled to capacity, so the equal
    // group may still carry more folded code-points and must walk one window deeper, as the serial
    // folded sort does.
    sz_size_t const fields_per_pgram = sz_argsort_casefold_fields_(sz_pgram_t);
    sz_pgram_t const lowest_field_mask = ((sz_pgram_t)1 << sz_argsort_casefold_field_bits_) - 1;
    sz_size_t frames_count = 1;
    frames[0].start = start_in_strings, frames[0].end = end_in_strings, frames[0].start_character = folded_skip_count;
    while (frames_count) {
        sz_sort_window_t const window = frames[--frames_count];
        sz_sort_export_casefold_window_serial_(strings, global_pgrams, global_order, window.start, window.end,
                                               window.start_character, reverse);
        sz_sort_quicksort_pgrams_sve_(global_pgrams, global_order, temporary_pgrams, temporary_order, window.start,
                                      window.end, top_count);

        sz_size_t nested_start = window.start;
        sz_size_t nested_end = window.start;
        while (nested_end != window.end) {
            if (top_count != 0 && nested_start >= top_count) break;

            sz_pgram_t current_pgram = global_pgrams[nested_start];
            while (nested_end != window.end && current_pgram == global_pgrams[nested_end]) ++nested_end;

            sz_pgram_t const decoded_pgram = reverse ? ~current_pgram : current_pgram;
            int has_multiple_strings = nested_end - nested_start > 1;
            int has_more_characters_in_each = (decoded_pgram & lowest_field_mask) != 0;
            if (has_multiple_strings && has_more_characters_in_each) {
                sz_sort_window_t const nested = {nested_start, nested_end, window.start_character + fields_per_pgram};
                frames[frames_count++] = nested;
            }
            else if (has_multiple_strings)
                sz_order_indices_ascending_(global_order + nested_start, nested_end - nested_start);
            nested_start = nested_end;
        }
    }
}

#if STRINGZILLA_TARGET_SVE
#if STRINGZILLA_FAMILY_SORT

STRINGZILLA_API sz_status_t sz_sort_order_sve(sz_strings_view_t const *strings, sz_size_t top_count, sz_bool_t reverse,
                                              sz_size_t *order, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // At 128 bits NEON leads: 53 vs 43 MB/s on Graviton 5 words, with serial at 50.
    if (svcntb() <= 16) return sz_sort_order_neon_(strings, allocator, order, top_count, reverse);

    sz_size_t count = strings->count;
    for (sz_size_t strings_index = 0; strings_index != count; ++strings_index) order[strings_index] = strings_index;
    if (count < 2) return sz_success_k;

    if (count <= 32 && !reverse) {
        sz_sort_insertion_(strings, order);
        return sz_success_k;
    }

    sz_allocator_t global_alloc;
    if (!allocator) {
        sz_status_t const status = sz_allocator_init_heap(&global_alloc);
        if (status != sz_success_k) return status;
        allocator = &global_alloc;
    }

    sz_size_t memory_usage = sizeof(sz_pgram_t) * count * 2 + sizeof(sz_size_t) * count +
                             sizeof(sz_sort_window_t) * count;
    sz_pgram_t *global_pgrams = (sz_pgram_t *)allocator->allocate(memory_usage, allocator->handle, STRINGZILLA_NULL);
    if (!global_pgrams) return sz_bad_alloc_k;
    sz_pgram_t *temporary_pgrams = global_pgrams + count;
    sz_size_t *temporary_order = (sz_size_t *)(temporary_pgrams + count);
    sz_sort_window_t *frames = (sz_sort_window_t *)(temporary_order + count);

    sz_sort_byte_windows_sve_(strings, global_pgrams, order, temporary_pgrams, temporary_order, 0, count, 0, top_count,
                              reverse, frames);

    allocator->free(global_pgrams, memory_usage, allocator->handle, STRINGZILLA_NULL);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sort_uncased_order_sve(                                          //
    sz_strings_view_t const *strings, sz_size_t top_count, sz_bool_t reverse, sz_size_t *order, //
    sz_allocator_t *allocator, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Shares the byte arg-sort's partition, and so its 128-bit NEON verdict.
    if (svcntb() <= 16) return sz_sort_uncased_order_neon_(strings, allocator, order, top_count, reverse);

    sz_size_t const count = strings->count;
    for (sz_size_t strings_index = 0; strings_index != count; ++strings_index) order[strings_index] = strings_index;
    if (count < 2) return sz_success_k;

    sz_allocator_t global_alloc;
    if (!allocator) {
        sz_status_t const status = sz_allocator_init_heap(&global_alloc);
        if (status != sz_success_k) return status;
        allocator = &global_alloc;
    }

    // Same layout as the byte arg-sort - working pgrams (count) + the partition's two scratch regions. The
    // SVE compress-store is exact, so no slack is needed. The folded export is stateless (re-folds the prefix
    // on demand), so unlike the earlier design there is no per-string cursor array.
    sz_size_t const memory_usage = sizeof(sz_pgram_t) * count * 2 + sizeof(sz_size_t) * count +
                                   sizeof(sz_sort_window_t) * count;
    sz_pgram_t *global_pgrams = (sz_pgram_t *)allocator->allocate(memory_usage, allocator->handle, STRINGZILLA_NULL);
    if (!global_pgrams) return sz_bad_alloc_k;
    sz_pgram_t *temporary_pgrams = global_pgrams + count;
    sz_size_t *temporary_order = (sz_size_t *)(temporary_pgrams + count);
    sz_sort_window_t *frames = (sz_sort_window_t *)(temporary_order + count);

    sz_sort_casefold_windows_sve_(strings, global_pgrams, order, temporary_pgrams, temporary_order, 0, count, 0,
                                  top_count, reverse, frames);

    allocator->free(global_pgrams, memory_usage, allocator->handle, STRINGZILLA_NULL);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_SORT

#endif // STRINGZILLA_TARGET_SVE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ARM64_SVE_
#endif // STRINGZILLA_ARCH_ARM64_

#endif // STRINGZILLA_SORT_SVE_H_
