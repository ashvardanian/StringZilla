/**
 *  @file include/stringzilla/intersect/icelake.h
 *  @author Ash Vardanian
 *  @date March 7, 2025
 *  @brief Ice Lake (AVX-512 VBMI+VAES) backend for set intersection.
 *
 *  @sa c/stringzilla/intersect.h
 */
#ifndef STRINGZILLA_INTERSECT_ICELAKE_H_
#define STRINGZILLA_INTERSECT_ICELAKE_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_ICELAKE_

#include "stringzilla/compare/serial.h"   // `sz_equal_serial_`
#include "stringzilla/intersect/serial.h" // `STRINGZILLA_INTERSECT_BUDGET`
#include "stringzilla/hash/icelake.h"     // `sz_hash_icelake_`, `sz_hash_state_short_x4_*_icelake_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  AVX512 implementation of the string search algorithms for Ice Lake and newer CPUs.
 *  Includes extensions:
 *      - 2017 Skylake: F, CD, ER, PF, VL, DQ, BW,
 *      - 2018 CannonLake: IFMA, VBMI,
 *      - 2019 Ice Lake: VPOPCNTDQ, VNNI, VBMI2, BITALG, GFNI, VPCLMULQDQ, VAES.
 *
 *  We are going to use VBMI2 for @c _mm256_maskz_compress_epi8. */
#if defined(__clang__) && STRINGZILLA_HAS_CLANG_EVEX512_
#pragma clang attribute push(                                                                                   \
    __attribute__((                                                                                             \
        target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vnni,bmi,bmi2,aes,vaes,sha,evex512"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                      \
    __attribute__((target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vnni,bmi,bmi2,aes,vaes,sha"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vbmi", "avx512vnni", "bmi", "bmi2", \
                   "aes", "vaes", "sha")
#endif

/**
 *  @brief Checks whether any two of the four 64-bit integers in a 256-bit vector are equal (i.e.,
 *      have collisions). Used to detect slot collisions before attempting a vectorized scatter into
 *      the hash table.
 *
 *  @param[in] values_u64x4 A 256-bit vector holding four 64-bit values [a, b, c, d].
 *  @return Non-zero if at least two of the four values are identical, zero otherwise.
 */
STRINGZILLA_INLINE int sz_u64x4_contains_collisions_haswell_(__m256i values_u64x4) {
    // Assume `values_u64x4` stores: [a, b, c, d].
    // 0xB1 produces [b, a, d, c], 0x4E produces [c, d, a, b], 0x1B produces [d, c, b, a].
    __m256i cmp1_u64x4 = _mm256_cmpeq_epi64(values_u64x4, _mm256_permute4x64_epi64(values_u64x4, 0xB1));
    __m256i cmp2_u64x4 = _mm256_cmpeq_epi64(values_u64x4, _mm256_permute4x64_epi64(values_u64x4, 0x4E));
    __m256i cmp3_u64x4 = _mm256_cmpeq_epi64(values_u64x4, _mm256_permute4x64_epi64(values_u64x4, 0x1B));

    // Combine the results from the three comparisons.
    __m256i cmp_u64x4 = _mm256_or_si256(_mm256_or_si256(cmp1_u64x4, cmp2_u64x4), cmp3_u64x4);

    // Each 64-bit lane comparison yields all ones if equal, so the movemask will be nonzero if any pair matched.
    int matches_mask = _mm256_movemask_epi8(cmp_u64x4);
    return matches_mask;
}

#if STRINGZILLA_TARGET_ICELAKE
#if STRINGZILLA_FAMILY_INTERSECT

STRINGZILLA_API sz_status_t sz_intersect_icelake(                                    //
    sz_strings_view_t const *first_strings, sz_strings_view_t const *second_strings, //
    sz_allocator_t *allocator, sz_u64_t seed, sz_size_t *intersection_count_ptr,     //
    sz_size_t *first_positions, sz_size_t *second_positions, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);

    // To join to unordered sets of strings, the simplest approach would be to hash them into a dynamically
    // allocated hash table and then iterate over the second set, checking for the presence of each element in the
    // hash table. This would require O(N) memory and O(N) time complexity, where N is the smaller set.
    sz_strings_view_t const *small_strings, *large_strings;
    sz_size_t *small_positions, *large_positions;
    if (first_strings->count <= second_strings->count) {
        small_strings = first_strings, large_strings = second_strings;
        small_positions = first_positions, large_positions = second_positions;
    }
    else {
        small_strings = second_strings, large_strings = first_strings;
        small_positions = second_positions, large_positions = first_positions;
    }

    // We may very well have nothing to join
    if (small_strings->count == 0) {
        *intersection_count_ptr = 0;
        return sz_success_k;
    }

    // Simplify usage in higher-level libraries, where wrapping custom allocators may be troublesome.
    sz_allocator_t global_alloc;
    if (!allocator) {
        sz_status_t const status = sz_allocator_init_heap(&global_alloc);
        if (status != sz_success_k) return status;
        allocator = &global_alloc;
    }

    // Allocate memory for the hash table and initialize it with 0xFF.
    // The higher is the `hash_table_slots` multiple - the more memory we will use,
    // but the less likely the collisions will be.
    sz_size_t const hash_table_slots = sz_size_bit_ceil(small_strings->count) * (1u << STRINGZILLA_INTERSECT_BUDGET);
    sz_assert_(hash_table_slots > small_strings->count && "A full table leaves a missing key probing forever");
    sz_size_t const bytes_per_entry = sizeof(sz_size_t) + sizeof(sz_u64_t);
    sz_size_t *table_positions = (sz_size_t *)allocator->allocate(hash_table_slots * bytes_per_entry, allocator->handle,
                                                                  STRINGZILLA_NULL);
    if (!table_positions) return sz_bad_alloc_k;
    sz_u64_t *table_hashes = (sz_u64_t *)(table_positions + hash_table_slots);
    memset(table_positions, 0xFF, hash_table_slots * bytes_per_entry);

    // Empty-slot sentinel for the 64-bit `table_hashes`: the `0xFF` fill makes every slot all-ones.
    // It must be a 64-bit constant, not `STRINGZILLA_SIZE_MAX` - on 32-bit targets `sz_size_t` is
    // 32-bit, so `STRINGZILLA_SIZE_MAX` (0xFFFFFFFF) never equals the 64-bit fill and the probe
    // loop spins forever.
    sz_u64_t const empty_slot = ~(sz_u64_t)0;
    // The top bit of a stored position marks a slot whose distinct value already produced a pair,
    // so a duplicate key on either side never emits again: the result stays a set of `min(counts)`
    // at most, never overflows the caller's `positions` arrays, and indices never reach that bit.
    sz_size_t const consumed_flag = (sz_size_t)1 << (sizeof(sz_size_t) * 8 - 1);

    // Conceptually the Ice Lake variant is similar to the serial one, except it takes advantage of:
    // - computing 4x individual high-quality hashes with `_mm512_aesenc_epi128`.
    // - gathering values from the hash-table using `_mm256_mmask_i64gather_epi64`.
    //
    // We still start by hashing the smaller set into the hash table, but we will process 4 entries
    // at a time and will separately handle values under 16 bytes fitting into one AES block and the
    // larger values.
    //
    // For larger entries, we will use a separate loop afterwards to decrease the likelihood of collisions
    // on the shorter entries, that can benefit from vectorized processing.
    sz_hash_state_aligned_for_short_x4_t batch_hashes_states_initial;
    sz_hash_state_short_x4_init_icelake_(&batch_hashes_states_initial, seed);
    sz_size_t count_longer = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t small_position = 0; small_position < small_strings->count;) {
        sz_string_view_t batch[4];
        sz_u256_vec_t batch_positions_vec;
        sz_size_t batch_size;
        for (batch_size = 0; batch_size < 4 && small_position < small_strings->count; ++small_position) {
            sz_size_t const position_in_block = small_position % sz_strings_block_views_k;
            if (!position_in_block) sz_strings_get_block_(small_strings, small_position, views);
            if (views[position_in_block].length > 16) {
                count_longer++;
                continue;
            }
            batch[batch_size] = views[position_in_block];
            batch_positions_vec.u64s[batch_size] = small_position;
            ++batch_size;
        }

        // If we couldn't populate the whole batch, fall back to the serial solution
        if (batch_size != 4) {
            for (sz_size_t batch_index = 0; batch_index < batch_size; ++batch_index) {
                sz_cptr_t const str = batch[batch_index].start;
                sz_size_t const length = batch[batch_index].length;
                sz_u64_t const hash = sz_hash_icelake_(str, length, seed);
                sz_size_t hash_slot = hash & (hash_table_slots - 1);
                // Implement linear probing to find the first free slot.
                // If we somehow face 2 different strings with same hash, we will export that hash 2 times!
                while (table_hashes[hash_slot] != empty_slot) hash_slot = (hash_slot + 1) & (hash_table_slots - 1);
                table_hashes[hash_slot] = hash;
                table_positions[hash_slot] = batch_positions_vec.u64s[batch_index];
            }
        }
        // The batch is successfully populated, let's use the vectorized solution
        else {
            // Now let's load the first bytes of each string.
            sz_u256_vec_t batch_hashes_vec;
            sz_u512_vec_t batch_prefixes_vec;
            batch_prefixes_vec.zmm = _mm512_castsi128_si512(
                _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[0].length), batch[0].start));
            batch_prefixes_vec.zmm = _mm512_inserti64x2(
                batch_prefixes_vec.zmm, _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[1].length), batch[1].start), 1);
            batch_prefixes_vec.zmm = _mm512_inserti64x2(
                batch_prefixes_vec.zmm, _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[2].length), batch[2].start), 2);
            batch_prefixes_vec.zmm = _mm512_inserti64x2(
                batch_prefixes_vec.zmm, _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[3].length), batch[3].start), 3);

            // Reuse the already computed state for hashes
            sz_hash_state_aligned_for_short_x4_t batch_hashes_states = batch_hashes_states_initial;
            sz_hash_state_short_x4_update_icelake_(&batch_hashes_states, batch_prefixes_vec.zmm);
            batch_hashes_vec.ymm = sz_hash_state_short_x4_finalize_icelake_(
                &batch_hashes_states, batch[0].length, batch[1].length, batch[2].length, batch[3].length);
            sz_assert_(batch_hashes_vec.u64s[0] == sz_hash_serial_(batch[0].start, batch[0].length, seed));
            sz_assert_(batch_hashes_vec.u64s[1] == sz_hash_serial_(batch[1].start, batch[1].length, seed));
            sz_assert_(batch_hashes_vec.u64s[2] == sz_hash_serial_(batch[2].start, batch[2].length, seed));
            sz_assert_(batch_hashes_vec.u64s[3] == sz_hash_serial_(batch[3].start, batch[3].length, seed));

            // Now let's perform an optimistic hash-table lookup using vectorized gathers
            sz_u256_vec_t batch_slots_vec, existing_hashes_vec;
            batch_slots_vec.ymm = _mm256_and_si256(batch_hashes_vec.ymm, _mm256_set1_epi64x(hash_table_slots - 1));

            // In case of very small inputs, it's more likely, that some of the 4x hashes or their slots will collide
            int const has_slot_collisions = sz_u64x4_contains_collisions_haswell_(batch_slots_vec.ymm);

            // Before scattering the new positions - gather the pre-existing ones.
            // In case of `has_slot_collisions`, this will practically be a "prefetch" operation.
            existing_hashes_vec.ymm = _mm256_mmask_i64gather_epi64(_mm256_setzero_si256(), 0xFF, batch_slots_vec.ymm,
                                                                   table_hashes, 8);

            // Check that we don't have any collisions - in that case each value will be
            // equal to `STRINGZILLA_SIZE_MAX`
            int const all_empty = _mm256_testc_si256(existing_hashes_vec.ymm, _mm256_set1_epi64x(-1));
            if (all_empty && !has_slot_collisions) {
                // Scatter the new positions
                _mm256_mask_i64scatter_epi64(table_hashes, 0xFF, batch_slots_vec.ymm, batch_hashes_vec.ymm, 8);
                _mm256_mask_i64scatter_epi64(table_positions, 0xFF, batch_slots_vec.ymm, batch_positions_vec.ymm, 8);
            }
            else {
                // We have a collision, let's resolve it with a serial solution
                for (sz_size_t batch_index = 0; batch_index < 4; ++batch_index) {
                    sz_size_t hash_slot = batch_slots_vec.u64s[batch_index] & (hash_table_slots - 1);
                    // Implement linear probing to find the first free slot.
                    // If we somehow face 2 different strings with same hash, we will export that hash 2 times!
                    while (table_hashes[hash_slot] != empty_slot) hash_slot = (hash_slot + 1) & (hash_table_slots - 1);
                    table_hashes[hash_slot] = batch_hashes_vec.u64s[batch_index];
                    table_positions[hash_slot] = batch_positions_vec.u64s[batch_index];
                }
            }
        }
    }

    // Now, let's cross-reference all shorter values from the larger collection.
    sz_size_t intersection_count = 0;
    for (sz_size_t large_position = 0; large_position < large_strings->count;) {
        sz_string_view_t batch[4];
        sz_u256_vec_t batch_positions_vec;
        sz_size_t batch_size;
        for (batch_size = 0; batch_size < 4 && large_position < large_strings->count; ++large_position) {
            sz_size_t const position_in_block = large_position % sz_strings_block_views_k;
            if (!position_in_block) sz_strings_get_block_(large_strings, large_position, views);
            if (views[position_in_block].length > 16) {
                count_longer++;
                continue;
            }
            batch[batch_size] = views[position_in_block];
            batch_positions_vec.u64s[batch_size] = large_position;
            ++batch_size;
        }

        // If we couldn't populate the whole batch, fall back to the serial solution
        if (batch_size != 4) {
            for (sz_size_t batch_index = 0; batch_index < batch_size; ++batch_index) {
                sz_cptr_t const str = batch[batch_index].start;
                sz_size_t const length = batch[batch_index].length;
                sz_u64_t const hash = sz_hash_icelake_(str, length, seed);
                sz_size_t hash_slot = hash & (hash_table_slots - 1);
                // Implement linear probing to resolve collisions.
                for (; table_hashes[hash_slot] != empty_slot; hash_slot = (hash_slot + 1) & (hash_table_slots - 1)) {
                    sz_u64_t small_hash = table_hashes[hash_slot];
                    if (small_hash != hash) continue;

                    // The hash matches, compare the strings.
                    sz_size_t const stored = table_positions[hash_slot];
                    sz_size_t const small_position = stored & ~consumed_flag;
                    sz_string_view_t small_view;
                    sz_strings_get_(small_strings, &small_position, 1, &small_view);
                    if (length != small_view.length) continue;

                    // Same hash may still imply different strings, so we need to compare them.
                    sz_bool_t const same = sz_equal_serial_(str, small_view.start, length);
                    if (same != sz_true_k) continue;

                    // This distinct value already contributed a pair, a duplicate key on either side, so don't re-emit.
                    if (stored & consumed_flag) break;

                    // Finally, there is a match: store the positions and mark the slot consumed.
                    small_positions[intersection_count] = small_position;
                    large_positions[intersection_count] = batch_positions_vec.u64s[batch_index];
                    ++intersection_count;
                    table_positions[hash_slot] = small_position | consumed_flag;
                    break;
                }
            }
        }
        // The batch is successfully populated, let's use the vectorized solution
        else {
            // Now let's load the first bytes of each string.
            sz_u256_vec_t batch_hashes_vec;
            sz_u512_vec_t batch_prefixes_vec;
            batch_prefixes_vec.zmm = _mm512_castsi128_si512(
                _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[0].length), batch[0].start));
            batch_prefixes_vec.zmm = _mm512_inserti64x2(
                batch_prefixes_vec.zmm, _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[1].length), batch[1].start), 1);
            batch_prefixes_vec.zmm = _mm512_inserti64x2(
                batch_prefixes_vec.zmm, _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[2].length), batch[2].start), 2);
            batch_prefixes_vec.zmm = _mm512_inserti64x2(
                batch_prefixes_vec.zmm, _mm_maskz_loadu_epi8(sz_u16_mask_until_(batch[3].length), batch[3].start), 3);

            // Reuse the already computed state for hashes
            sz_hash_state_aligned_for_short_x4_t batch_hashes_states = batch_hashes_states_initial;
            sz_hash_state_short_x4_update_icelake_(&batch_hashes_states, batch_prefixes_vec.zmm);
            batch_hashes_vec.ymm = sz_hash_state_short_x4_finalize_icelake_(
                &batch_hashes_states, batch[0].length, batch[1].length, batch[2].length, batch[3].length);
            sz_assert_(batch_hashes_vec.u64s[0] == sz_hash_serial_(batch[0].start, batch[0].length, seed));
            sz_assert_(batch_hashes_vec.u64s[1] == sz_hash_serial_(batch[1].start, batch[1].length, seed));
            sz_assert_(batch_hashes_vec.u64s[2] == sz_hash_serial_(batch[2].start, batch[2].length, seed));
            sz_assert_(batch_hashes_vec.u64s[3] == sz_hash_serial_(batch[3].start, batch[3].length, seed));

            // Now let's perform an optimistic hash-table lookup using vectorized gathers.
            sz_u256_vec_t batch_slots_vec, existing_hashes_vec;
            batch_slots_vec.ymm = _mm256_and_si256(batch_hashes_vec.ymm, _mm256_set1_epi64x(hash_table_slots - 1));

            // Before scattering the new positions - gather the pre-existing ones.
            // This can help us detect values:
            // - that are definitely missing in the hash table, if the slot is just NULL-ed
            // - that may be present in the hash table, and need to be validated in the loop
            existing_hashes_vec.ymm = _mm256_mmask_i64gather_epi64(_mm256_setzero_si256(), 0xFF, batch_slots_vec.ymm,
                                                                   table_hashes, 8);

            // Check if we already have all of those slots populated with exactly the same values
            int const same_hashes = _mm256_movemask_epi8(
                _mm256_cmpeq_epi64(existing_hashes_vec.ymm, batch_hashes_vec.ymm));
            int const nulled_hashes = _mm256_movemask_epi8(
                _mm256_cmpeq_epi64(existing_hashes_vec.ymm, _mm256_set1_epi64x(-1)));

            // Now for every one of the 4 hashed values we can have several outcomes:
            // - it's an "empty" value → no match
            // - it's a different hash → continue probing
            // - it's the same hash for a different string, so we have a rare collision → continue probing
            // - it's the same hash for the same string, so we have a match → export
            //
            // That logic is too complex to be effectively handled by SIMD, so we switch back to serial code.
            for (sz_size_t batch_index = 0; batch_index < 4; ++batch_index) {
                sz_cptr_t const str = batch[batch_index].start;
                sz_size_t const length = batch[batch_index].length;
                sz_u64_t const hash = batch_hashes_vec.u64s[batch_index];
                int const same_hash = (same_hashes >> (8 * batch_index)) & 0xFF;
                int const nulled_hash = (nulled_hashes >> (8 * batch_index)) & 0xFF;
                if (nulled_hash) continue;

                sz_size_t hash_slot = batch_slots_vec.u64s[batch_index];
                // This optimization may look like just one less  memory load,
                // but it will help us produce a different set of branches and will affect
                // the branch prediction quality on the CPU backend.
                if (same_hash) {
                    // The hash matches, compare the strings.
                    sz_size_t const stored = table_positions[hash_slot];
                    sz_size_t const small_position = stored & ~consumed_flag;
                    sz_string_view_t small_view;
                    sz_strings_get_(small_strings, &small_position, 1, &small_view);
                    if (length == small_view.length) {
                        // Same hash may still imply different strings, so we need to compare them.
                        sz_bool_t const same = sz_equal_serial_(str, small_view.start, length);
                        if (same == sz_true_k) {
                            // This distinct value already produced a pair, so skip the duplicate key.
                            if (stored & consumed_flag) continue;
                            // Finally, there is a match, store the positions and mark the slot consumed.
                            small_positions[intersection_count] = small_position;
                            large_positions[intersection_count] = batch_positions_vec.u64s[batch_index];
                            ++intersection_count;
                            table_positions[hash_slot] = small_position | consumed_flag;
                            // Now go to the next value in the batch.
                            continue;
                        }
                    }
                    // If any of the conditions above didn't hold, just continue probing.
                    hash_slot = (hash_slot + 1) & (hash_table_slots - 1);
                }

                // Implement linear probing to resolve collisions.
                for (; table_hashes[hash_slot] != empty_slot; hash_slot = (hash_slot + 1) & (hash_table_slots - 1)) {
                    sz_u64_t small_hash = table_hashes[hash_slot];
                    if (small_hash != hash) continue;

                    // The hash matches, compare the strings.
                    sz_size_t const stored = table_positions[hash_slot];
                    sz_size_t const small_position = stored & ~consumed_flag;
                    sz_string_view_t small_view;
                    sz_strings_get_(small_strings, &small_position, 1, &small_view);
                    if (length != small_view.length) continue;

                    // Same hash may still imply different strings, so we need to compare them.
                    sz_bool_t const same = sz_equal_serial_(str, small_view.start, length);
                    if (same != sz_true_k) continue;

                    // This distinct value already contributed a pair, a duplicate key on either side, so don't re-emit.
                    if (stored & consumed_flag) break;

                    // Finally, there is a match: store the positions and mark the slot consumed.
                    small_positions[intersection_count] = small_position;
                    large_positions[intersection_count] = batch_positions_vec.u64s[batch_index];
                    ++intersection_count;
                    table_positions[hash_slot] = small_position | consumed_flag;
                    break;
                }
            }
        }
    }

    // TODO: Consider one more level of partitioning, separating the values into [17:64] and [64:] ranges.
    if (count_longer) {
        // At this point only large values are remaining, let's process them with the code identical to our
        // serial solution, but dispatching the right Ice Lake kernel under the hood.
        memset(table_positions, 0xFF, hash_table_slots * bytes_per_entry);

        // Hash the smaller set into the hash table using the default available backend.
        for (sz_size_t small_position = 0; small_position < small_strings->count; ++small_position) {
            sz_size_t const position_in_block = small_position % sz_strings_block_views_k;
            if (!position_in_block) sz_strings_get_block_(small_strings, small_position, views);
            sz_size_t const length = views[position_in_block].length;
            if (length <= 16) continue; //! This is the only difference from the serial solution
            sz_u64_t const hash = sz_hash_icelake_(views[position_in_block].start, length, seed);
            sz_size_t hash_slot = hash & (hash_table_slots - 1);
            // Implement linear probing to find the first free slot.
            // If we somehow face 2 different strings with same hash, we will export that hash 2 times!
            while (table_hashes[hash_slot] != empty_slot) hash_slot = (hash_slot + 1) & (hash_table_slots - 1);
            table_hashes[hash_slot] = hash;
            table_positions[hash_slot] = small_position;
        }

        // Iterate over the larger set and check for the presence of each element in the hash table.
        for (sz_size_t large_position = 0; large_position < large_strings->count; ++large_position) {
            sz_size_t const position_in_block = large_position % sz_strings_block_views_k;
            if (!position_in_block) sz_strings_get_block_(large_strings, large_position, views);
            sz_size_t const length = views[position_in_block].length;
            if (length <= 16) continue; //! This is the only difference from the serial solution
            sz_cptr_t const str = views[position_in_block].start;
            sz_u64_t const hash = sz_hash_icelake_(str, length, seed);
            sz_size_t hash_slot = hash & (hash_table_slots - 1);

            // Implement linear probing to resolve collisions.
            for (; table_hashes[hash_slot] != empty_slot; hash_slot = (hash_slot + 1) & (hash_table_slots - 1)) {
                sz_u64_t small_hash = table_hashes[hash_slot];
                if (small_hash != hash) continue;

                // The hash matches, compare the strings.
                sz_size_t const stored = table_positions[hash_slot];
                sz_size_t const small_position = stored & ~consumed_flag;
                sz_string_view_t small_view;
                sz_strings_get_(small_strings, &small_position, 1, &small_view);
                if (length != small_view.length) continue;

                // Same hash may still imply different strings, so we need to compare them.
                sz_bool_t const same = sz_equal_serial_(str, small_view.start, length);
                if (same != sz_true_k) continue;

                // This distinct value already contributed a pair, a duplicate key on either side, so don't re-emit.
                if (stored & consumed_flag) break;

                // Finally, there is a match: store the positions and mark the slot consumed.
                small_positions[intersection_count] = small_position;
                large_positions[intersection_count] = large_position;
                ++intersection_count;
                table_positions[hash_slot] = small_position | consumed_flag;
                break;
            }
        }
    }

    // Finalize
    allocator->free(table_positions, hash_table_slots * bytes_per_entry, allocator->handle, STRINGZILLA_NULL);
    *intersection_count_ptr = intersection_count;
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_INTERSECT

#endif // STRINGZILLA_TARGET_ICELAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_ICELAKE_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_INTERSECT_ICELAKE_H_
