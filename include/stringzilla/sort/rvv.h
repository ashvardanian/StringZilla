/**
 *  @file include/stringzilla/sort/rvv.h
 *  @author Ash Vardanian
 *  @date June 14, 2026
 *  @brief RISC-V Vector (RVV 1.0) backend for sorting string collections.
 *
 *  Mirrors the SVE backend's length-agnostic, out-of-place 3-way QuickSort partition. RVV has an
 *  exact <tt>__riscv_vcompress_vm_u64m*</tt> (the analogue of SVE's @c svcompact_u64), so each
 *  @c vsetvl strip's smaller / equal / greater lanes are packed to the front and stored
 *  contiguously with no left-pack table and no region slack (unlike NEON's @c vqtbl2q
 *  compaction). @c __riscv_vcpop_m_b64 counts the surviving lanes for the cursor advance.
 *  Compaction preserves lane order, so the partition is @b stable - matching the
 *  stable-by-default contract - and the recursion / stability / reverse / top-K / uncased
 *  machinery is reused verbatim from <tt>sort/serial.h</tt>.
 *
 *  Vector-length-agnostic: correct at VLEN 128 / 256 / 512 / 1024, because every strip is bounded
 *  by @c __riscv_vsetvl_e64m1 and stores are masked to the per-strip surviving count.
 *
 *  @sa c/stringzilla/sort.h
 */
#ifndef STRINGZILLA_SORT_RVV_H_
#define STRINGZILLA_SORT_RVV_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_RISCV64_
#if STRINGZILLA_ARCH_RISCV64_RVV_

#include "stringzilla/sort/serial.h" // `sz_sort_window_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/**
 *  @brief The most important part of the QuickSort algorithm partitioning the elements
 *      around the pivot.
 *  @note Unlike the serial algorithm, uses compressed stores to filter and move the elements
 *      around the pivot.
 *  @sa Identical in shape to the @b SVE implementation, but uses variable-length RVV @c vsetvl
 *      strips and the @c __riscv_vcompress_vm_u64m1 primitive in place of @c svcompact_u64.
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
STRINGZILLA_INLINE void sz_sort_3way_partition_rvv_(sz_pgram_t *const initial_pgrams, sz_size_t *const initial_order,
                                                    sz_pgram_t *const partitioned_pgrams,
                                                    sz_size_t *const partitioned_order,
                                                    sz_size_t const start_in_strings, sz_size_t const end_in_strings,
                                                    sz_size_t *const first_pivot_offset,
                                                    sz_size_t *const last_pivot_offset) {
    sz_size_t const count = end_in_strings - start_in_strings;

    // Choose the pivot with Sedgewick's method.
    sz_pgram_t const *pivot_pgram_ptr = sz_strings_partitioning_pivot_(initial_pgrams + start_in_strings, count);
    sz_pgram_t const pivot_pgram = *pivot_pgram_ptr;

    // Count elements smaller and greater than the pivot, one `vsetvl` strip at a time.
    sz_size_t count_smaller = 0, count_greater = 0;
    for (sz_size_t block_index = start_in_strings; block_index < end_in_strings;) {
        sz_size_t const vector_length = __riscv_vsetvl_e64m1(end_in_strings - block_index);
        vuint64m1_t pgrams_u64m1 = __riscv_vle64_v_u64m1((sz_u64_t const *)(initial_pgrams + block_index),
                                                         vector_length);
        vbool64_t smaller_b64 = __riscv_vmsltu_vx_u64m1_b64(pgrams_u64m1, pivot_pgram, vector_length);
        vbool64_t greater_b64 = __riscv_vmsgtu_vx_u64m1_b64(pgrams_u64m1, pivot_pgram, vector_length);
        count_smaller += __riscv_vcpop_m_b64(smaller_b64, vector_length);
        count_greater += __riscv_vcpop_m_b64(greater_b64, vector_length);
        block_index += vector_length;
    }

    sz_size_t const count_equal = count - count_smaller - count_greater;
    sz_assert_(count_equal >= 1 && "The pivot must be present in the collection.");
    sz_assert_(count_smaller + count_equal + count_greater == count && "The partitioning must be exhaustive.");

    // Set offsets for each partition.
    sz_size_t smaller_offset = start_in_strings;
    sz_size_t equal_offset = start_in_strings + count_smaller;
    sz_size_t greater_offset = start_in_strings + count_smaller + count_equal;

    // Partition elements into three segments using exact compressed stores.
    for (sz_size_t block_index = start_in_strings; block_index < end_in_strings;) {
        sz_size_t const vector_length = __riscv_vsetvl_e64m1(end_in_strings - block_index);
        vuint64m1_t pgrams_u64m1 = __riscv_vle64_v_u64m1((sz_u64_t const *)(initial_pgrams + block_index),
                                                         vector_length);
        vuint64m1_t order_u64m1 = __riscv_vle64_v_u64m1((sz_u64_t const *)(initial_order + block_index), vector_length);

        vbool64_t smaller_b64 = __riscv_vmsltu_vx_u64m1_b64(pgrams_u64m1, pivot_pgram, vector_length);
        vbool64_t greater_b64 = __riscv_vmsgtu_vx_u64m1_b64(pgrams_u64m1, pivot_pgram, vector_length);
        // The equal lanes are the active lanes that are neither smaller nor greater, so a NOR derives them
        // without a third compare; lanes past `vector_length` are ignored by the bounded compress / store.
        vbool64_t equal_b64 = __riscv_vmnor_mm_b64(smaller_b64, greater_b64, vector_length);

        // Compress the elements that satisfy the predicate and store them contiguously. A compress of count
        // zero is a no-op, so no per-segment branch guards the stores.
        sz_size_t block_count_smaller = __riscv_vcpop_m_b64(smaller_b64, vector_length);
        sz_size_t block_count_equal = __riscv_vcpop_m_b64(equal_b64, vector_length);
        sz_size_t block_count_greater = __riscv_vcpop_m_b64(greater_b64, vector_length);

        vuint64m1_t comp_smaller_pgrams_u64m1 = __riscv_vcompress_vm_u64m1(pgrams_u64m1, smaller_b64, vector_length);
        vuint64m1_t comp_smaller_order_u64m1 = __riscv_vcompress_vm_u64m1(order_u64m1, smaller_b64, vector_length);
        __riscv_vse64_v_u64m1((sz_u64_t *)(partitioned_pgrams + smaller_offset), comp_smaller_pgrams_u64m1,
                              block_count_smaller);
        __riscv_vse64_v_u64m1((sz_u64_t *)(partitioned_order + smaller_offset), comp_smaller_order_u64m1,
                              block_count_smaller);
        smaller_offset += block_count_smaller;

        vuint64m1_t comp_equal_pgrams_u64m1 = __riscv_vcompress_vm_u64m1(pgrams_u64m1, equal_b64, vector_length);
        vuint64m1_t comp_equal_order_u64m1 = __riscv_vcompress_vm_u64m1(order_u64m1, equal_b64, vector_length);
        __riscv_vse64_v_u64m1((sz_u64_t *)(partitioned_pgrams + equal_offset), comp_equal_pgrams_u64m1,
                              block_count_equal);
        __riscv_vse64_v_u64m1((sz_u64_t *)(partitioned_order + equal_offset), comp_equal_order_u64m1,
                              block_count_equal);
        equal_offset += block_count_equal;

        vuint64m1_t comp_greater_pgrams_u64m1 = __riscv_vcompress_vm_u64m1(pgrams_u64m1, greater_b64, vector_length);
        vuint64m1_t comp_greater_order_u64m1 = __riscv_vcompress_vm_u64m1(order_u64m1, greater_b64, vector_length);
        __riscv_vse64_v_u64m1((sz_u64_t *)(partitioned_pgrams + greater_offset), comp_greater_pgrams_u64m1,
                              block_count_greater);
        __riscv_vse64_v_u64m1((sz_u64_t *)(partitioned_order + greater_offset), comp_greater_order_u64m1,
                              block_count_greater);
        greater_offset += block_count_greater;
        block_index += vector_length;
    }

    // Copy back.
    memcpy(initial_pgrams + start_in_strings, partitioned_pgrams + start_in_strings, count * sizeof(sz_pgram_t));
    memcpy(initial_order + start_in_strings, partitioned_order + start_in_strings, count * sizeof(sz_size_t));

    // Return the offsets of the equal elements.
    *first_pivot_offset = start_in_strings + count_smaller;
    *last_pivot_offset = start_in_strings + count_smaller + count_equal - 1;
}

/**
 *  @brief Recursive Quick-Sort implementation backing both the @c sz_sort_order_rvv and
 *      @c sz_sort_pgrams_rvv_, and using the @c sz_sort_3way_partition_rvv_ under the hood.
 *  @sa Identical in shape to the @b SVE implementation, but uses variable-length RVV
 *      @c vsetvl strips.
 *
 *  @param[in,out] initial_pgrams Pgram array to sort in place.
 *  @param[in,out] initial_order Corresponding order array, permuted in sync with @p initial_pgrams.
 *  @param[out] temporary_pgrams Scratch buffer of the same size as @p initial_pgrams,
 *      used during partitioning.
 *  @param[out] temporary_order Scratch buffer of the same size as @p initial_order,
 *      used during partitioning.
 *  @param[in] start_in_strings First index (inclusive) of the range to sort.
 *  @param[in] end_in_strings One-past-the-last index of the range to sort.
 *  @param[in] top_count Global top-K cut-off forwarded to the partitioner; 0 fully sorts the range.
 */
STRINGZILLA_OUTLINED void sz_sort_quicksort_pgrams_rvv_(sz_pgram_t *initial_pgrams, sz_size_t *initial_order,
                                                        sz_pgram_t *temporary_pgrams, sz_size_t *temporary_order,
                                                        sz_size_t const start_in_strings,
                                                        sz_size_t const end_in_strings, sz_size_t const top_count) {
    sz_size_t const count = end_in_strings - start_in_strings;
    if (count <= 32) {
        // For very small arrays use a simple stable insertion sort.
        sz_sort_pgrams_insertion_(initial_pgrams + start_in_strings, count, initial_order + start_in_strings);
        return;
    }

    sz_size_t first_pivot_index, last_pivot_index;
    sz_sort_3way_partition_rvv_(initial_pgrams, initial_order, temporary_pgrams, temporary_order, start_in_strings,
                                end_in_strings, &first_pivot_index, &last_pivot_index);

    if (start_in_strings + 1 < first_pivot_index)
        sz_sort_quicksort_pgrams_rvv_(initial_pgrams, initial_order, temporary_pgrams, temporary_order,
                                      start_in_strings, first_pivot_index, top_count);
    if (last_pivot_index + 2 < end_in_strings && (top_count == 0 || last_pivot_index + 1 < top_count))
        sz_sort_quicksort_pgrams_rvv_(initial_pgrams, initial_order, temporary_pgrams, temporary_order,
                                      last_pivot_index + 1, end_in_strings, top_count);
}

STRINGZILLA_INLINE sz_status_t sz_sort_pgrams_rvv_(sz_pgram_t *pgrams, sz_size_t count, sz_allocator_t *allocator,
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

    // Allocate temporary memory for partitioning. The RVV compress-store is exact, so no slack is needed.
    sz_size_t memory_usage = sizeof(sz_pgram_t) * count + sizeof(sz_size_t) * count;
    sz_pgram_t *temporary_pgrams = (sz_pgram_t *)allocator->allocate(memory_usage, allocator->handle, STRINGZILLA_NULL);
    sz_size_t *temporary_order = (sz_size_t *)(temporary_pgrams + count);
    if (!temporary_pgrams) return sz_bad_alloc_k;

    sz_sort_quicksort_pgrams_rvv_(pgrams, order, temporary_pgrams, temporary_order, 0, count, 0);

    allocator->free(temporary_pgrams, memory_usage, allocator->handle, STRINGZILLA_NULL);
    return sz_success_k;
}

/**
 *  @brief Quick-Sort adaptation for strings, processing them a few N-grams at a time.
 *
 *  Combines @c sz_sort_export_byte_window_serial_ with @c sz_sort_quicksort_pgrams_rvv_,
 *  then walks every group of equal pgrams one window deeper.
 *
 *  Identical in shape to the @b SVE implementation, but uses variable-length RVV @c vsetvl strips.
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
STRINGZILLA_OUTLINED void sz_sort_byte_windows_rvv_(sz_strings_view_t const *const strings,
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
        sz_sort_quicksort_pgrams_rvv_(global_pgrams, global_order, temporary_pgrams, temporary_order, window.start,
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

/** Uncased twin of @c sz_sort_byte_windows_rvv_: the folded code-point export stays scalar and
 *  shared with the serial backend, while the pgrams it produces are sorted with the RVV partition,
 *  which is where RVV beats the fully serial uncased path. */
STRINGZILLA_OUTLINED void sz_sort_casefold_windows_rvv_(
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
        sz_sort_quicksort_pgrams_rvv_(global_pgrams, global_order, temporary_pgrams, temporary_order, window.start,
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

#if STRINGZILLA_TARGET_RVV
#if STRINGZILLA_FAMILY_SORT

STRINGZILLA_API sz_status_t sz_sort_order_rvv(sz_strings_view_t const *strings, sz_size_t top_count, sz_bool_t reverse,
                                              sz_size_t *order, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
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

    sz_sort_byte_windows_rvv_(strings, global_pgrams, order, temporary_pgrams, temporary_order, 0, count, 0, top_count,
                              reverse, frames);

    allocator->free(global_pgrams, memory_usage, allocator->handle, STRINGZILLA_NULL);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sort_uncased_order_rvv(                                          //
    sz_strings_view_t const *strings, sz_size_t top_count, sz_bool_t reverse, sz_size_t *order, //
    sz_allocator_t *allocator, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);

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
    // RVV compress-store is exact, so no slack is needed. The folded export is stateless (re-folds the prefix
    // on demand), so unlike the earlier design there is no per-string cursor array.
    sz_size_t const memory_usage = sizeof(sz_pgram_t) * count * 2 + sizeof(sz_size_t) * count +
                                   sizeof(sz_sort_window_t) * count;
    sz_pgram_t *global_pgrams = (sz_pgram_t *)allocator->allocate(memory_usage, allocator->handle, STRINGZILLA_NULL);
    if (!global_pgrams) return sz_bad_alloc_k;
    sz_pgram_t *temporary_pgrams = global_pgrams + count;
    sz_size_t *temporary_order = (sz_size_t *)(temporary_pgrams + count);
    sz_sort_window_t *frames = (sz_sort_window_t *)(temporary_order + count);

    sz_sort_casefold_windows_rvv_(strings, global_pgrams, order, temporary_pgrams, temporary_order, 0, count, 0,
                                  top_count, reverse, frames);

    allocator->free(global_pgrams, memory_usage, allocator->handle, STRINGZILLA_NULL);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_SORT

#endif // STRINGZILLA_TARGET_RVV

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_RISCV64_RVV_
#endif // STRINGZILLA_ARCH_RISCV64_

#endif // STRINGZILLA_SORT_RVV_H_
