/**
 *  @file include/stringzilla/utf8_uncased_fold/simt.cuh
 *  @author Ash Vardanian
 *  @date October 2, 2026
 *  @brief The kernel and launch CUDA and ROCm share for UTF-8 case folding: a text cut into tiles,
 *      every thread folding one stretch of a tile twice, once to measure it and once to write it
 *      where the tiles before it end.
 *
 *  The fold is the serial tier's, held as tables rather than as its ladder of comparisons: a
 *  warp's lanes fold different letters, and each switch of the ladder becomes an indirect branch
 *  they take one target at a time, while the tables cost every lane the same two dependent loads.
 *  The tables are generated from @c sz_unicode_fold_codepoint_, and the device tests fold every
 *  codepoint against it.
 *
 *  A tile learns where its output begins from the tiles before it, which publish their folded sizes
 *  in turn through the caller's own length slot, as the @b Chained @b Tiles of <tt>types.cuh</tt> do, so a
 *  round needs no scratch beyond the slot it reports into.
 *
 *  Written in C, as every <tt>.cuh</tt> in this library is. Each vendor hands its own runtime steps to
 *  the launch, from <tt>cuda.cuh</tt> and <tt>rocm.cuh</tt> beside this file.
 *
 *  @sa c/stringzilla/utf8_uncased_fold.h
 *  @sa include/stringzilla/utf8_uncased_fold/cuda.cuh
 *  @sa include/stringzilla/utf8_uncased_fold/rocm.cuh
 */
#ifndef STRINGZILLA_UTF8_UNCASED_FOLD_SIMT_CUH_
#define STRINGZILLA_UTF8_UNCASED_FOLD_SIMT_CUH_

#include "stringzilla/types.cuh" // `sz_chain_utf8_cut_simt_`

#include "stringzilla/utf8_uncased_fold/serial.h" // `sz_utf8_lead_may_fold_`

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Fold Tables

/** One codepoint's folded UTF-8, carried in registers rather than in a buffer. */
typedef struct sz_utf8_folded_image_t {

    /** The folded bytes, the first in the lowest byte. */
    sz_u64_t bytes;

    /** How many folded bytes there are, from one to six. */
    sz_u8_t length;

    /** Bit @c index marks the byte at @c index as the last of a folded rune. */
    sz_u8_t rune_ends;
} sz_utf8_folded_image_t;

/** The @p length UTF-8 bytes of a well-formed @p rune, the first in the lowest byte. */
STRINGZILLA_DEVICE sz_u32_t sz_rune_image_simt_(sz_rune_t rune, sz_rune_length_t length) {
    sz_u32_t const low = 0x80u | (rune & 0x3Fu), middle = 0x80u | (rune >> 6 & 0x3Fu),
                   high = 0x80u | (rune >> 12 & 0x3Fu);
    switch (length) {
    case sz_rune_1byte_k: return rune;
    case sz_rune_2bytes_k: return (0xC0u | rune >> 6) | low << 8;
    case sz_rune_3bytes_k: return (0xE0u | rune >> 12) | middle << 8 | low << 16;
    default: return (0xF0u | rune >> 18) | high << 8 | middle << 16 | low << 24;
    }
}

/** The fold of a well-formed @p rune that encodes in @p length bytes, from two dependent loads. */
STRINGZILLA_DEVICE sz_utf8_folded_image_t sz_unicode_fold_image_simt_(sz_rune_t rune, sz_rune_length_t length) {
#include "stringzilla/utf8_uncased_fold/tables.h" // `sz_unicode_fold_pages_simt_`, held here so unused units emit none
    sz_utf8_folded_image_t image;
    sz_size_t const page = rune >> sz_unicode_fold_page_bits_simt_k;
    sz_u32_t const entry = page < sizeof(sz_unicode_fold_pages_simt_)
                               ? sz_unicode_fold_images_simt_[(sz_size_t)sz_unicode_fold_pages_simt_[page]
                                                                  << sz_unicode_fold_page_bits_simt_k |
                                                              (rune & ((1u << sz_unicode_fold_page_bits_simt_k) - 1))]
                               : 0;
    if ((entry & 0xC0u) == 0x80u) {
        sz_u64_t const expansion = sz_unicode_fold_expansions_simt_[entry >> 8];
        image.bytes = expansion & 0xFFFFFFFFFFFFull;
        image.length = (sz_u8_t)(expansion >> 48);
        image.rune_ends = (sz_u8_t)(expansion >> 56);
        return image;
    }
    if (entry) {
        sz_u8_t const lead = (sz_u8_t)entry;
        image.bytes = entry;
        image.length = (sz_u8_t)(1 + (lead >= 0xC0u) + (lead >= 0xE0u) + (lead >= 0xF0u));
    }
    else {
        image.bytes = sz_rune_image_simt_(rune, length);
        image.length = (sz_u8_t)length;
    }
    image.rune_ends = (sz_u8_t)(1u << (image.length - 1));
    return image;
}

/** Folds the codepoint at @p text into @p image and returns the source bytes it spans; a byte
 *  beginning no codepoint folds to itself and ends no rune, which is how a walk tells it apart. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_fold_next_simt_(sz_u8_t const *text, sz_u8_t const *end,
                                                     sz_utf8_folded_image_t *image) {
    sz_u8_t const lead = *text;
    sz_rune_t rune;
    sz_rune_length_t rune_length;
    if (lead < 0x80) {
        image->bytes = sz_ascii_fold_(lead), image->length = 1, image->rune_ends = 1;
        return 1;
    }
    rune_length = sz_rune_decode((sz_cptr_t)text, (sz_cptr_t)end, &rune);
    if (rune_length == sz_rune_invalid_k) {
        image->bytes = lead, image->length = 1, image->rune_ends = 0;
        return 1;
    }
    // Nothing under this lead byte folds, so the codepoint's own bytes are its folded image.
    if (sz_utf8_lead_may_fold_(lead)) *image = sz_unicode_fold_image_simt_(rune, rune_length);
    else
        image->bytes = sz_rune_image_simt_(rune, rune_length), image->length = (sz_u8_t)rune_length,
        image->rune_ends = (sz_u8_t)(1u << (rune_length - 1));
    return rune_length;
}

/** Folds the codepoint ending right before @p end into @p image and returns the source bytes it
 *  spans, as @c sz_utf8_folded_reverse_iter_prev_ steps back; a last byte ending no codepoint begun
 *  at or after @p start folds to itself and ends no rune, as the forward step leaves it. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_fold_prev_simt_(sz_u8_t const *start, sz_u8_t const *end,
                                                     sz_utf8_folded_image_t *image) {
    sz_u8_t const *lead = end - 1;
    sz_size_t back;
    if (*lead < 0x80) return sz_utf8_fold_next_simt_(lead, end, image);
    for (back = 0; back < 3 && lead > start && sz_utf8_is_continuation_(*lead); ++back) --lead;
    if (lead + sz_utf8_fold_next_simt_(lead, end, image) == end && image->rune_ends) return (sz_size_t)(end - lead);
    image->bytes = end[-1], image->length = 1, image->rune_ends = 0;
    return 1;
}

#pragma endregion Fold Tables

#pragma region Fold Kernel

/** Threads one block folds a tile with, which every vendor's launch passes as its block size. */
enum { sz_utf8_uncased_fold_threads_simt_k = 256 };

/** Folds @p source from @p begin to @p end into @p target, or only measures it when @p target is
 *  null, decoding against the whole text's @p length as the serial walk does. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_uncased_fold_span_simt_(sz_u8_t const *source, sz_size_t length, sz_size_t begin,
                                                             sz_size_t end, sz_u8_t *target) {
    sz_size_t folded = 0, index;
    sz_utf8_folded_image_t image;
    while (begin < end) {
        begin += sz_utf8_fold_next_simt_(source + begin, source + length, &image);
        if (target)
            for (index = 0; index != image.length; ++index)
                target[folded + index] = (sz_u8_t)(image.bytes >> (8 * index));
        folded += image.length;
    }
    return folded;
}

/** Folds one tile of @p source, @p tile_bytes wide, of the @p tiles a round cuts it into, measuring
 *  each thread's stretch first and writing it once the chain says where the tile begins; the
 *  stretches scan with @p block_scan. */
STRINGZILLA_DEVICE void sz_utf8_uncased_fold_tile_simt_(sz_u8_t const *source, sz_size_t length, sz_size_t tile_bytes,
                                                        sz_size_t tiles, sz_u8_t *target, sz_size_t *target_length,
                                                        sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *,
                                                                                unsigned)) {
    __shared__ sz_size_t shared[sz_utf8_uncased_fold_threads_simt_k];
    sz_size_t const ticket = sz_chain_ticket_simt_(target_length);
    sz_size_t const tile_begin = ticket * tile_bytes, tile_end = sz_min_of_two(tile_begin + tile_bytes, length);
    sz_size_t const thread_bytes = sz_size_divide_round_up(tile_end - tile_begin, (sz_size_t)blockDim.x);
    sz_size_t const begin = sz_chain_utf8_cut_simt_(source, length,
                                                    sz_min_of_two(tile_begin + threadIdx.x * thread_bytes, tile_end));
    sz_size_t const end = sz_chain_utf8_cut_simt_(
        source, length, sz_min_of_two(tile_begin + (threadIdx.x + 1) * thread_bytes, tile_end));
    sz_size_t tile_total;
    sz_size_t const preceding = block_scan(
        sz_utf8_uncased_fold_span_simt_(source, length, begin, end, STRINGZILLA_NULL), shared, &tile_total,
        sz_utf8_uncased_fold_threads_simt_k);
    sz_size_t const tile_offset = sz_chain_offset_simt_(target_length, ticket, tiles, tile_total);
    sz_utf8_uncased_fold_span_simt_(source, length, begin, end, target + tile_offset + preceding);
}

#pragma endregion Fold Kernel

#pragma region Fold Launch

/** Bytes one thread folds at the least, which keeps a short text to few tiles. */
enum { sz_utf8_uncased_fold_thread_bytes_simt_k = 64 };

/**
 *  @brief Folds @p source into @p target on the caller's current device, the length landing in
 *      @p target_length once @p stream is joined.
 *  @return @c sz_success_k once enqueued, @c sz_unexpected_dimensions_k for a text whose fold the
 *      length slot cannot count, or @c sz_device_memory_mismatch_k when a buffer or the slot is not
 *      memory the device reaches.
 *  @note Enqueues and returns, allocating nothing and joining nothing.
 */
STRINGZILLA_INLINE sz_status_t sz_utf8_uncased_fold_launch_simt_(
    sz_cptr_t source, sz_size_t source_length, sz_ptr_t target, sz_size_t *target_length, void const *kernel,
    sz_memory_accessible_simt_t memory_accessible, sz_fill_simt_t fill, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_u8_t const *launch_source = (sz_u8_t const *)source;
    sz_u8_t *launch_target = (sz_u8_t *)target;
    sz_size_t *launch_target_length = target_length;
    sz_size_t launch_length = source_length, tile_bytes, tiles;
    void *arguments[6];
    dim3 grid, block;
    sz_status_t status;
    if ((sz_u64_t)source_length > ((sz_u64_t)1 << sz_chain_chained_shift_k) / sz_utf8_fold_max_expansion_k)
        return sz_unexpected_dimensions_k;
    if (!memory_accessible(target_length, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (source_length && (!memory_accessible(source, source_length) ||
                          !memory_accessible(target, source_length * sz_utf8_fold_max_expansion_k)))
        return sz_device_memory_mismatch_k;
    status = fill(target_length, sizeof(sz_size_t), 0, stream);
    if (status != sz_success_k || !source_length) return status;

    tiles = sz_chain_tiles_simt_(
        source_length, (sz_size_t)sz_utf8_uncased_fold_threads_simt_k * sz_utf8_uncased_fold_thread_bytes_simt_k,
        &tile_bytes);
    grid.x = (unsigned)tiles, grid.y = 1, grid.z = 1;
    block.x = sz_utf8_uncased_fold_threads_simt_k, block.y = 1, block.z = 1;
    arguments[0] = &launch_source, arguments[1] = &launch_length, arguments[2] = &tile_bytes;
    arguments[3] = &tiles, arguments[4] = &launch_target, arguments[5] = &launch_target_length;
    return launch(kernel, grid, block, arguments, 0, stream);
}

#pragma endregion Fold Launch

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_UTF8_UNCASED_FOLD_SIMT_CUH_
