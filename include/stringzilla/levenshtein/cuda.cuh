/**
 *  @file include/stringzilla/levenshtein/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA host side of Levenshtein distances: the rung buckets, the launch geometry and the
 *      @c _cuda exports, over the walks of <tt>levenshtein/simt.cuh</tt>.
 *
 *  A batch is bucketed by rung key at @c sz_levenshtein_engine_init_scoped_cuda_, so one launch
 *  carries only queries that share an entry point, and the occupancy walk each of those entry
 *  points needs is paid there rather than once per round. The batch is compiled into a host block
 *  that the init copies once into device memory, which the kernels alone read: the byte planes are
 *  built there by a kernel from queries staged in device memory; the rune planes are built on the
 *  host before that copy, an init being allowed to join where a round is not.
 *
 *  Everything but the CUDA tier's own entry points and exports serves the Blackwell tier too, whose
 *  warped blocks take over the tiles of blocks not yet started.
 *
 *  @sa include/stringzilla/levenshtein/simt.cuh
 *  @sa include/stringzilla/levenshtein/blackwell.cuh
 *  @sa include/stringzilla/levenshtein/rocm.cuh
 */
#ifndef STRINGZILLA_LEVENSHTEIN_CUDA_CUH_
#define STRINGZILLA_LEVENSHTEIN_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"             // `sz_lanes_broadcast_cuda_`
#include "stringzilla/levenshtein/simt.cuh" // `sz_levenshtein_long_arguments_simt_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Entry Points

/** Threads a block runs when the device cannot be asked; the register budget differs per word
 *  count, so the launcher takes what the occupancy calculator answers for the entry point it is
 *  about to launch instead. */
enum { sz_levenshtein_candidates_per_block_cuda_k = 128 };

/** Rounds of candidates one block's tile holds on the rungs where every thread sweeps its own, so a
 *  thread done early draws more instead of idling; a warped rung's tile holds one, its grid as wide
 *  as the batch, as the device then balances whole warps across its multiprocessors. */
enum { sz_levenshtein_warp_tile_rounds_cuda_k = 4 };

/** Query symbols one byte lane of a Myers word holds, which is the longest query the byte rung
 *  takes, and one sixteen-bit lane holds, which is the longest query either narrow rung takes. */
enum {
    sz_levenshtein_byte_lanes_symbols_max_cuda_k = 8,
    sz_levenshtein_short_lanes_symbols_max_cuda_k = 16,
};

/** Words one lane of a warped candidate owns, which is what selects the rung's entry point. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_warp_words_per_lane_cuda_(sz_size_t words) {
    return sz_size_divide_round_up(words, sz_levenshtein_gpu_warp_lanes_k);
}

/** Threads one tiled block runs: a tile-column per warp. */
enum { sz_levenshtein_tiled_threads_per_block_cuda_k = sz_levenshtein_tiled_warps_per_block_simt_k * 32 };

/**
 *  @brief Publishes that @p tile_column finished the tile-row @p counter belongs to, releasing
 *      the frontier writes before it.
 *
 *  The release is spelled in PTX because the library's C tiers cannot reach @c cuda::atomic_ref,
 *  and because the alternative - a @c __threadfence next to a @c volatile store - orders every
 *  prior access of the thread where one location's release is all the protocol needs, and costs a
 *  membar this form does not. Only the lane that wrote the frontier calls it, so the release orders
 *  its own stores and nothing has to argue about what a warp barrier carries across lanes.
 */
STRINGZILLA_DEVICE void sz_levenshtein_publish_cuda_(sz_u32_t *counter, sz_u32_t tile_column) {
    sz_u32_t const published = tile_column + 1u;
    asm volatile("st.release.gpu.u32 [%0], %1;" : : "l"(counter), "r"(published) : "memory");
}

/**
 *  @brief Spins until @p tile_column finished the tile-row @p counter belongs to, acquiring
 *      its frontier writes.
 *
 *  Every lane of the warp polls, not just one: the warp's loads of a single address collapse into
 *  one transaction, so the traffic is a lane-0 poll's, and each lane's own acquire orders each
 *  lane's own reads.
 */
STRINGZILLA_DEVICE void sz_levenshtein_await_cuda_(sz_u32_t const *counter, sz_u32_t tile_column) {
    sz_u32_t observed = 0;
    do asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(observed) : "l"(counter) : "memory");
    while (observed <= tile_column);
}

/**
 *  @brief One CUDA tier's entry points into the walks, which its exports hand the host side.
 *
 *  @c cudaLaunchKernel takes the host-side symbol of a @c __global__, so each table is what a
 *  chevron launch would have selected, spelled as data, and addressed by word count or by the
 *  words each lane owns.
 */
typedef struct sz_levenshtein_entry_points_cuda_t {

    /** The threaded byte rung, one entry point per word count. */
    void const *threaded[sz_levenshtein_thread_words_max_simt_k];

    /** The threaded rune rung, one entry point per word count. */
    void const *threaded_utf8[sz_levenshtein_thread_words_max_simt_k];

    /** The warped byte rung, one entry point per words-per-lane. */
    void const *warped[sz_levenshtein_gpu_warp_words_per_lane_max_k];

    /** The warped rune rung, one entry point per words-per-lane. */
    void const *warped_utf8[sz_levenshtein_gpu_warp_words_per_lane_max_k];

    /** The device-spanning wavefront over long byte pairs. */
    void const *tiled;

    /** The narrow byte rungs: four candidates to a word in bytes, then two in sixteen bits. */
    void const *narrow[2];

    /** One thread per long pair, for the pairs the tiled wavefront does not take. */
    void const *long_pairs;

    /** The byte planes of a batch of queries, one block per query. */
    void const *masks;

    /** The tally of a round's candidates per length key. */
    void const *length_counts;

    /** The first position of every length key, from its tally. */
    void const *length_offsets;

    /** The longest-first order of a round's candidates, from the length keys' positions. */
    void const *length_scatter;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_levenshtein_entry_points_cuda_t;

#pragma endregion Entry Points

#pragma region Myers Engine

/**
 *  @brief Threads a sweep gives a block on this device, for the entry point it is about to launch.
 *
 *  Register pressure moves the residency ceiling from one word count to the next, so the block
 *  landing the most warps per multiprocessor is the device's answer and not a constant's. The walk
 *  stops at @c sz_levenshtein_candidates_per_block_max_simt_k rather than at what the entry point
 *  allows, since past it a block schedules too coarsely for what its residency returns; ties below
 *  it go to the wider block.
 */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_per_block_cuda_(void const *entry_point) {
    return sz_block_size_cuda_(entry_point, 0, sz_levenshtein_candidates_per_block_max_simt_k,
                               sz_levenshtein_candidates_per_block_cuda_k);
}

/** Candidates one thread takes, which is the lanes a query of @p length symbols leaves
 *  in one register. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_lanes_per_thread_cuda_(sz_size_t length) {
    return length <= sz_levenshtein_byte_lanes_symbols_max_cuda_k ? 4 : 2;
}

/** Candidates a batch must carry before a narrow rung is launched at all, which the device's own
 *  residency scales. @c STRINGZILLA_SIZE_MAX where the device cannot be asked, so the threaded rung
 *  keeps every batch. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_lanes_candidates_min_cuda_(void) {
    sz_size_t const resident_threads = sz_device_multiprocessors_cuda_() * sz_device_threads_per_multiprocessor_cuda_();
    return resident_threads ? resident_threads * sz_levenshtein_gpu_lanes_waves_min_k : STRINGZILLA_SIZE_MAX;
}

/** Query buckets and launch geometry at the start of the engine's allocation. */
typedef struct sz_levenshtein_head_cuda_t {

    /** Number of word-count buckets plus the two narrow-kernel buckets. */
    sz_size_t buckets;

    /** Minimum candidate count for the narrow kernels. */
    sz_size_t candidates_min;

    /** Threads per block for the byte-lane and short-lane kernels. */
    sz_size_t narrow_per_block[2];

    /** Threads per block for the tiled walk, a tile-column per warp. */
    sz_size_t tiled_per_block;

    /** Blocks of the one-thread long pass the device holds at once, zero without long queries. */
    sz_size_t long_resident;

    /** Blocks of the tiled walk the device holds at once, zero without long byte queries. */
    sz_size_t tiled_resident;

    /** Whether a tiled pair may spread over blocks, which only a cooperative launch admits. */
    sz_bool_t tiled_cooperative;

    /** @b [buckets+1] bucket boundaries in @c order. */
    sz_size_t *bucket_offsets;

    /** @b [buckets] thread counts per block for the wide kernels. */
    sz_size_t *per_block;

    /** @b [count] query indices grouped by bucket. */
    sz_u32_t *order;

    /** @b [count+1] query byte offsets into @c query_text. */
    sz_size_t *query_offsets;

    /** Empty and long query indices, grouped by length after the short-query buckets. */
    sz_levenshtein_length_bucket_t long_buckets[sz_levenshtein_length_buckets_k];

    /** Packed long byte queries used by the tiled kernel. */
    sz_ptr_t query_text;
} sz_levenshtein_head_cuda_t;

/** The rung key a query of @p length symbols launches from: the two narrow lanes, then one
 *  key per word. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_bucket_cuda_(sz_size_t length) {
    if (length <= sz_levenshtein_byte_lanes_symbols_max_cuda_k) return 0;
    if (length <= sz_levenshtein_short_lanes_symbols_max_cuda_k) return 1;
    return 1 + sz_levenshtein_query_words(length);
}

/** Rung keys a batch whose widest query spans @p words words can reach. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_buckets_cuda_(sz_size_t words) { return words + 2; }

/** Query words the wide rung of @p bucket steps, the two narrow keys sharing the
 *  one-word entry points. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_bucket_words_cuda_(sz_size_t bucket) {
    return bucket <= 1 ? 1 : bucket - 1;
}

/** Bytes the tier-private head takes ahead of a batch of @p count queries spanning
 *  @p buckets rung keys. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_head_bytes_cuda_(sz_size_t count, sz_size_t buckets) {
    return sizeof(sz_levenshtein_head_cuda_t) + (2 * buckets + 1) * sizeof(sz_size_t) + count * sizeof(sz_u32_t);
}

/**
 *  @brief The entry point @p bucket 's wide rung reaches: one candidate per thread, or one per warp
 *      past the crossing.
 *
 *  A narrow query's verticals fit one thread's registers, and nothing beats keeping the recurrence
 *  there. A wider one spreads them across a warp, where the skew turns the carry between words
 *  into one shuffle.
 */
STRINGZILLA_INLINE void const *sz_levenshtein_entry_point_cuda_(sz_levenshtein_entry_points_cuda_t const *entry_points,
                                                                sz_levenshtein_symbol_t symbol, sz_size_t bucket) {
    sz_size_t const words = sz_levenshtein_bucket_words_cuda_(bucket);
    if (words < sz_levenshtein_gpu_warp_words_min_k)
        return symbol == sz_levenshtein_bytes_k ? entry_points->threaded[words - 1]
                                                : entry_points->threaded_utf8[words - 1];
    sz_size_t const per_lane = sz_levenshtein_warp_words_per_lane_cuda_(words);
    return symbol == sz_levenshtein_bytes_k ? entry_points->warped[per_lane - 1]
                                            : entry_points->warped_utf8[per_lane - 1];
}

/** Points the head's tables into the block, buckets the batch by rung key, and asks the device
 *  its geometry once, for the tier whose @p entry_points the rounds will launch. */
STRINGZILLA_INLINE void sz_levenshtein_bind_head_cuda_(sz_levenshtein_engine_t *engine, sz_size_t buckets_bound,
                                                       sz_levenshtein_entry_points_cuda_t const *entry_points) {
    sz_levenshtein_head_cuda_t *const head = (sz_levenshtein_head_cuda_t *)engine->tables.host;
    sz_size_t *const tables = (sz_size_t *)sz_advance_bytes_(engine->tables.host, sizeof(sz_levenshtein_head_cuda_t));
    sz_size_t cursors[sz_levenshtein_gpu_words_max_k + 2];
    head->buckets = sz_levenshtein_buckets_cuda_(
        sz_min_of_two(sz_levenshtein_engine_words_max_(engine), (sz_size_t)sz_levenshtein_gpu_words_max_k));
    head->bucket_offsets = tables;
    head->per_block = tables + buckets_bound + 1;
    head->order = (sz_u32_t *)(tables + 2 * buckets_bound + 1);

    // A counting sort by rung key, so one launch only ever carries queries that share an entry point.
    for (sz_size_t bucket = 0; bucket != head->buckets + 1; ++bucket) head->bucket_offsets[bucket] = 0;
    for (sz_size_t index = 0; index != engine->count; ++index)
        if (engine->lengths[index] &&
            sz_levenshtein_query_words(engine->lengths[index]) <= sz_levenshtein_gpu_words_max_k)
            ++head->bucket_offsets[sz_levenshtein_bucket_cuda_(engine->lengths[index]) + 1];
    for (sz_size_t bucket = 1; bucket != head->buckets + 1; ++bucket)
        head->bucket_offsets[bucket] += head->bucket_offsets[bucket - 1];
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket) cursors[bucket] = head->bucket_offsets[bucket];
    for (sz_size_t index = 0; index != engine->count; ++index)
        if (engine->lengths[index] &&
            sz_levenshtein_query_words(engine->lengths[index]) <= sz_levenshtein_gpu_words_max_k)
            head->order[cursors[sz_levenshtein_bucket_cuda_(engine->lengths[index])]++] = (sz_u32_t)index;

    for (sz_size_t bucket = 0; bucket != sz_levenshtein_length_buckets_k; ++bucket)
        head->long_buckets[bucket] = (sz_levenshtein_length_bucket_t) {0, 0, 0};
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const length = engine->lengths[index];
        if (length && sz_levenshtein_query_words(length) <= sz_levenshtein_gpu_words_max_k) continue;
        sz_levenshtein_length_bucket_t *const bucket = head->long_buckets + sz_levenshtein_length_bucket_(length);
        ++bucket->count;
        bucket->length_max = sz_max_of_two(bucket->length_max, length);
    }
    for (sz_size_t bucket = 0, offset = head->bucket_offsets[head->buckets]; bucket != sz_levenshtein_length_buckets_k;
         ++bucket) {
        head->long_buckets[bucket].offset = offset;
        cursors[bucket] = offset;
        offset += head->long_buckets[bucket].count;
    }
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const length = engine->lengths[index];
        if (length && sz_levenshtein_query_words(length) <= sz_levenshtein_gpu_words_max_k) continue;
        head->order[cursors[sz_levenshtein_length_bucket_(length)]++] = (sz_u32_t)index;
    }

    // Every driver round trip a round would otherwise pay: the residency floor once, and one
    // occupancy walk per entry point the batch can reach, which the buckets fixed here and no later
    // call can widen.
    head->candidates_min = sz_levenshtein_lanes_candidates_min_cuda_();
    head->narrow_per_block[0] = sz_levenshtein_per_block_cuda_(entry_points->narrow[0]);
    head->narrow_per_block[1] = sz_levenshtein_per_block_cuda_(entry_points->narrow[1]);
    head->tiled_per_block = sz_levenshtein_tiled_threads_per_block_cuda_k;
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket)
        head->per_block[bucket] = head->bucket_offsets[bucket] == head->bucket_offsets[bucket + 1]
                                      ? 0
                                      : sz_levenshtein_per_block_cuda_(
                                            sz_levenshtein_entry_point_cuda_(entry_points, engine->symbol, bucket));

    sz_bool_t long_queries = sz_false_k, tiled = sz_false_k;
    for (sz_size_t bucket = 0; bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        if (!head->long_buckets[bucket].count) continue;
        long_queries = sz_true_k;
        if (sz_levenshtein_long_tiled_simt_(engine->symbol, head->long_buckets[bucket].length_max)) tiled = sz_true_k;
    }
    sz_size_t const multiprocessors = sz_device_multiprocessors_cuda_();
    head->long_resident = long_queries
                              ? multiprocessors * sz_resident_blocks_cuda_(entry_points->long_pairs,
                                                                           sz_levenshtein_long_threads_simt_k, 0)
                              : 0;
    head->tiled_resident =
        tiled ? multiprocessors * sz_resident_blocks_cuda_(entry_points->tiled, head->tiled_per_block, 0) : 0;
    head->tiled_cooperative = tiled && sz_device_attribute_cuda_(cudaDevAttrCooperativeLaunch) ? sz_true_k : sz_false_k;
}

/**
 *  @brief Stages the batch's query texts where the device reads them and builds every
 *      byte plane there.
 *  @note Joins @p stream, which is what lets the staging be released; only an init is allowed to.
 */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_build_masks_cuda_(sz_levenshtein_engine_t *engine,
                                                                sz_strings_view_t const *queries,
                                                                sz_levenshtein_entry_points_cuda_t const *entry_points,
                                                                sz_stream_t stream) {
    if (!queries->count) return sz_success_k;
    sz_size_t texts_bytes = 0;
    sz_string_view_t query_views[sz_strings_block_views_k];
    for (sz_size_t index = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, query_views);
        texts_bytes += query_views[index % sz_strings_block_views_k].length;
    }
    sz_size_t const views_bytes = queries->count * sizeof(sz_string_view_t);
    sz_size_t const staged_bytes = views_bytes + texts_bytes;
    sz_ptr_t const staged = (sz_ptr_t)engine->tables.allocator.allocate(staged_bytes, engine->tables.allocator.handle,
                                                                        stream);
    if (!staged) return sz_bad_alloc_k;
    sz_ptr_t const staged_device = (sz_ptr_t)sz_allocate_device_cuda_(staged_bytes, STRINGZILLA_NULL, stream);
    if (!staged_device) {
        engine->tables.allocator.free(staged, staged_bytes, engine->tables.allocator.handle, stream);
        return sz_bad_alloc_k;
    }
    sz_string_view_t *const views = (sz_string_view_t *)staged;
    sz_ptr_t const arena = staged + views_bytes;
    for (sz_size_t index = 0, written = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, query_views);
        sz_string_view_t const query = query_views[index % sz_strings_block_views_k];
        for (sz_size_t byte = 0; byte != query.length; ++byte) arena[written + byte] = query.start[byte];
        views[index].start = staged_device + views_bytes + written, views[index].length = query.length;
        written += query.length;
    }

    sz_levenshtein_engine_t const device_engine = sz_levenshtein_engine_on_device_(engine);
    sz_size_t const masks_bytes = engine->masks_offsets[engine->count] * sizeof(sz_u64_t);
    sz_status_t status = sz_copy_cuda_(staged_device, staged, staged_bytes, stream);
    if (status == sz_success_k) status = sz_fill_cuda_((void *)device_engine.masks, masks_bytes, 0, stream);
    for (sz_size_t first = 0; first < queries->count && status == sz_success_k;
         first += sz_levenshtein_gpu_grid_rows_max_k) {
        sz_levenshtein_engine_t launch_engine = device_engine;
        sz_string_view_t const *launch_views = (sz_string_view_t const *)staged_device;
        sz_size_t launch_first = first;
        void *arguments[3];
        arguments[0] = &launch_engine, arguments[1] = &launch_views, arguments[2] = &launch_first;
        dim3 grid, block;
        grid.x = 1, grid.z = 1;
        grid.y = (unsigned)sz_min_of_two(queries->count - first, (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
        block.x = sz_levenshtein_masks_threads_simt_k, block.y = 1, block.z = 1;
        status = sz_launch_cuda_(entry_points->masks, grid, block, arguments, 0, stream);
    }
    // Both stagings outlive the builder only as long as the join below takes, even after a refusal.
    sz_status_t const joined = sz_stream_synchronize_cuda_(stream);
    if (status == sz_success_k) status = joined;
    sz_free_device_cuda_(staged_device, staged_bytes, STRINGZILLA_NULL, stream);
    engine->tables.allocator.free(staged, staged_bytes, engine->tables.allocator.handle, stream);
    return status;
}

/** Prepares @p queries on the device the caller already made current, for the tier whose
 *  @p entry_points the rounds will launch, which is every step of
 *  @c sz_levenshtein_engine_init_scoped_cuda_ but the device scope. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_init_cuda_(sz_levenshtein_engine_t *engine,
                                                                sz_strings_view_t const *queries,
                                                                sz_levenshtein_symbol_t symbol,
                                                                sz_levenshtein_entry_points_cuda_t const *entry_points,
                                                                sz_allocator_t *allocator, sz_stream_t stream) {
    sz_allocator_t host;
    if (allocator) host = *allocator;
    else if (sz_allocator_init_heap(&host) != sz_success_k) return sz_bad_alloc_k;
    if (queries->count > 0xFFFFFFFFu) return sz_unexpected_dimensions_k;

    sz_size_t longest = 0, text_bytes = 0, all_text_bytes = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    if (queries->count > (STRINGZILLA_SIZE_MAX / sizeof(sz_string_view_t)) - 1) return sz_unexpected_dimensions_k;
    for (sz_size_t index = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, views);
        sz_size_t const bytes = views[index % sz_strings_block_views_k].length;
        if (bytes > 0xFFFFFF00u) return sz_unexpected_dimensions_k;
        if (bytes > STRINGZILLA_SIZE_MAX - all_text_bytes) return sz_unexpected_dimensions_k;
        all_text_bytes += bytes;
        longest = sz_max_of_two(longest, bytes);
        if (symbol == sz_levenshtein_bytes_k && bytes > sz_levenshtein_gpu_words_max_k * 64) text_bytes += bytes;
    }
    if (all_text_bytes > STRINGZILLA_SIZE_MAX - queries->count * sizeof(sz_string_view_t))
        return sz_unexpected_dimensions_k;
    sz_size_t const buckets_bound = sz_levenshtein_buckets_cuda_(
        sz_min_of_two(longest / 64 + (longest % 64 != 0), (sz_size_t)sz_levenshtein_gpu_words_max_k));
    sz_size_t const head_bytes = (sz_levenshtein_head_bytes_cuda_(queries->count, buckets_bound) + 7) & ~(sz_size_t)7;
    sz_size_t const offsets_bytes = (queries->count + 1) * sizeof(sz_size_t);
    if (head_bytes > STRINGZILLA_SIZE_MAX - offsets_bytes ||
        text_bytes > STRINGZILLA_SIZE_MAX - head_bytes - offsets_bytes)
        return sz_unexpected_dimensions_k;
    sz_status_t status = sz_levenshtein_engine_init_(queries, symbol, entry_points->capability,
                                                     head_bytes + offsets_bytes + text_bytes, &host, stream, engine);
    if (status != sz_success_k) return status;
    sz_levenshtein_bind_head_cuda_(engine, buckets_bound, entry_points);
    sz_levenshtein_head_cuda_t *const head = (sz_levenshtein_head_cuda_t *)engine->tables.host;
    head->query_offsets = (sz_size_t *)sz_advance_bytes_(engine->tables.host, head_bytes);
    head->query_text = (sz_ptr_t)head->query_offsets + offsets_bytes;
    head->query_offsets[0] = 0;
    for (sz_size_t index = 0, written = 0; index != queries->count; ++index) {
        head->query_offsets[index] = written;
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, views);
        sz_string_view_t const query = views[index % sz_strings_block_views_k];
        if (symbol == sz_levenshtein_bytes_k && query.length > sz_levenshtein_gpu_words_max_k * 64) {
            memcpy(head->query_text + written, query.start, query.length);
            written += query.length;
        }
        head->query_offsets[index + 1] = written;
    }

    // The rune planes are the host's, a page table being a scan with no counterpart here, so they
    // travel with the mirror; the byte planes are built by a kernel straight into the device copy.
    if (symbol == sz_levenshtein_runes_k) sz_levenshtein_engine_fill_(engine, queries);
    status = sz_engine_mirror_cuda_(&engine->tables, stream);
    if (status != sz_success_k) {
        sz_levenshtein_engine_free_(engine, stream);
        return status;
    }
    if (symbol != sz_levenshtein_runes_k)
        status = sz_levenshtein_build_masks_cuda_(engine, queries, entry_points, stream);
    if (status != sz_success_k) {
        sz_free_device_cuda_(engine->tables.device, engine->tables.bytes, STRINGZILLA_NULL, stream);
        sz_levenshtein_engine_free_(engine, stream);
    }
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_init_scoped_cuda_(
    sz_levenshtein_engine_t *engine, sz_strings_view_t const *queries, sz_levenshtein_symbol_t symbol,
    sz_levenshtein_entry_points_cuda_t const *entry_points, sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_levenshtein_engine_t built;
    memset(&built, 0, sizeof(built));
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_levenshtein_engine_init_cuda_(&built, queries, symbol, entry_points, allocator, stream);
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) *engine = built;
    return status;
}

/** Launches whichever rung's entry point the caller chose, over a grid of candidate tiles
 *  by prepared queries. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_cuda_(void const *entry_point, sz_size_t blocks, sz_size_t queries,
                                                           sz_size_t per_block, sz_stream_t stream,
                                                           sz_levenshtein_engine_t engine, sz_u32_t const *order,
                                                           sz_strings_view_t candidates, sz_size_t *distances,
                                                           sz_size_t distances_stride, sz_size_t bound,
                                                           sz_size_t const *candidate_order) {
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = (unsigned)queries, grid.z = 1;
    block.x = (unsigned)per_block, block.y = 1, block.z = 1;
    // Only the threaded rungs declare the last argument; a launch reads what its kernel declares.
    void *arguments[7];
    arguments[0] = &engine, arguments[1] = &order, arguments[2] = &candidates, arguments[3] = &distances;
    arguments[4] = &distances_stride, arguments[5] = &bound, arguments[6] = &candidate_order;
    return sz_launch_cuda_(entry_point, grid, block, arguments, 0, stream);
}

/** Whether @p bucket launches a narrow rung, which packs short queries' candidates into lanes and
 *  so never draws through a candidate order. */
STRINGZILLA_INLINE sz_bool_t sz_levenshtein_narrow_cuda_(sz_levenshtein_engine_t const *engine, sz_size_t bucket,
                                                         sz_size_t candidates_count) {
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    // A query short enough to leave a word's bits unused shares that word between candidates, which
    // pays once the batch is wide enough to keep the narrower grid resident; the lanes read a byte
    // map, so a rune batch keeps the threaded rung whatever its queries are worth.
    return bucket <= 1 && engine->symbol == sz_levenshtein_bytes_k && candidates_count >= head->candidates_min
               ? sz_true_k
               : sz_false_k;
}

/** Turns @p counts into the first position of every key, in one block, in 32 bits, as the host
 *  keeps a round's candidates below 2^31. */
STRINGZILLA_DEVICE void sz_levenshtein_length_offsets_cuda_(sz_size_t *counts) {
    __shared__ sz_size_t scanned[sz_levenshtein_length_keys_simt_k];
    sz_size_t total;
    counts[threadIdx.x] = sz_block_scan_bounded_cuda_(counts[threadIdx.x], scanned, &total,
                                                      sz_levenshtein_length_keys_simt_k);
}

/** Enqueues the longest-first order of @p candidates into @p storage: the cursors of every length
 *  key, then the order itself. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_order_longest_cuda_(
    sz_strings_view_t candidates, sz_size_t *storage, sz_levenshtein_entry_points_cuda_t const *entry_points,
    sz_stream_t stream) {
    sz_size_t *candidate_order = storage + sz_levenshtein_length_keys_simt_k;
    // The length keys' offsets scan in 32 bits.
    sz_assert_(candidates.count <= 0x7FFFFFFFull);
    // One resident wave of blocks walks the batch, as wider grids would only add tallies to merge.
    sz_size_t const wave = sz_device_multiprocessors_cuda_() * sz_device_threads_per_multiprocessor_cuda_() /
                           sz_levenshtein_length_keys_simt_k;
    dim3 const grid((unsigned)sz_max_of_two(
        (sz_size_t)1,
        sz_min_of_two(sz_size_divide_round_up(candidates.count, sz_levenshtein_length_keys_simt_k), wave))),
        block(sz_levenshtein_length_keys_simt_k);
    void *counts_arguments[] = {&candidates, &storage};
    void *offsets_arguments[] = {&storage};
    void *scatter_arguments[] = {&candidates, &storage, &candidate_order};
    sz_status_t status = sz_fill_cuda_(storage, sz_levenshtein_length_keys_simt_k * sizeof(sz_size_t), 0, stream);
    if (status == sz_success_k)
        status = sz_launch_cuda_(entry_points->length_counts, grid, block, counts_arguments, 0, stream);
    if (status == sz_success_k)
        status = sz_launch_cuda_(entry_points->length_offsets, dim3(1), block, offsets_arguments, 0, stream);
    if (status == sz_success_k)
        status = sz_launch_cuda_(entry_points->length_scatter, grid, block, scatter_arguments, 0, stream);
    return status;
}

/** Launches @p blocks tiled blocks per pair over @p pairs pairs, admitting several cooperatively so
 *  every producer stays resident. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_tiled_cuda_(void const *entry_point, sz_size_t blocks,
                                                                 sz_size_t pairs, sz_size_t per_block, void **arguments,
                                                                 sz_stream_t stream) {
    dim3 const grid((unsigned)blocks, (unsigned)pairs, 1), block((unsigned)per_block, 1, 1);
    if (blocks == 1) return sz_launch_cuda_(entry_point, grid, block, arguments, 0, stream);
    cudaStream_t const queue = sz_stream_queue_cuda_(stream);
    return cudaLaunchCooperativeKernel(entry_point, grid, block, arguments, 0, queue) == cudaSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Enqueues one pass of the bucket of long @p queries over all of @p candidates in slices of
 *  @p layout , the tiled one handing its longest candidates, which @p batch draws first, the most
 *  blocks each, and doubling its slices from there. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_long_pass_cuda_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_levenshtein_length_bucket_t queries,
    sz_levenshtein_long_layout_simt_t layout, sz_levenshtein_long_arguments_simt_t batch, sz_size_t *distances,
    sz_ptr_t workspace, sz_levenshtein_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    sz_levenshtein_engine_t launched = sz_levenshtein_engine_on_device_(engine);
    sz_strings_view_t launched_candidates = *candidates;
    // A pair's wavefront is as wide as its tile-columns, so this many pairs fill the device alone.
    sz_size_t const spread = sz_size_divide_round_up(layout.progress_cells,
                                                     sz_levenshtein_tiled_warps_per_block_simt_k);
    sz_size_t const filling = layout.tiled && head->tiled_cooperative
                                  ? sz_max_of_two((sz_size_t)1, head->tiled_resident / spread)
                                  : layout.pairs;
    batch.scratch_stride = layout.scratch_stride, batch.progress_cells = layout.progress_cells;
    batch.progress_offset = layout.scratch_stride * layout.pairs;
    sz_size_t const query_chunk = sz_min_of_two(queries.count, layout.pairs);
    for (sz_size_t query = 0; query < queries.count;) {
        sz_size_t const query_count = sz_min_of_two(queries.count - query, query_chunk);
        sz_size_t const candidates_max = layout.pairs / query_count;
        sz_size_t candidates_chunk = layout.tiled ? sz_min_of_two(candidates_max,
                                                                  sz_max_of_two((sz_size_t)1, filling / query_count))
                                                  : candidates_max;
        batch.query_first = queries.offset + query;
        for (sz_size_t candidate = 0; candidate < candidates->count;) {
            batch.candidate_first = candidate;
            batch.candidate_count = sz_min_of_two(candidates->count - candidate, candidates_chunk);
            batch.pair_count = query_count * batch.candidate_count;
            void *arguments[] = {&launched, &launched_candidates, &distances, &workspace, &batch};
            sz_status_t status;
            if (layout.tiled) {
                status = sz_fill_cuda_(workspace + batch.progress_offset,
                                       batch.pair_count * layout.progress_cells * sizeof(sz_u32_t), 0, stream);
                if (status != sz_success_k) return status;
                sz_size_t const blocks = head->tiled_cooperative && batch.pair_count < head->tiled_resident
                                             ? sz_min_of_two(spread, head->tiled_resident / batch.pair_count)
                                             : 1;
                status = sz_levenshtein_launch_tiled_cuda_(entry_points->tiled, blocks, batch.pair_count,
                                                           head->tiled_per_block, arguments, stream);
                candidates_chunk = sz_min_of_two(candidates_max, candidates_chunk * 2);
            }
            else {
                sz_size_t const blocks = sz_size_divide_round_up(batch.pair_count, sz_levenshtein_long_threads_simt_k);
                status = sz_launch_cuda_(entry_points->long_pairs, dim3((unsigned)blocks, 1, 1),
                                         dim3(sz_levenshtein_long_threads_simt_k, 1, 1), arguments, 0, stream);
            }
            if (status != sz_success_k) return status;
            candidate += batch.candidate_count;
        }
        query += query_count;
    }
    return sz_success_k;
}

/** Enqueues every bucket of long queries against all of @p candidates, drawn in @p candidate_order
 *  where it is set: the tiled pass over a byte bucket, then the one-thread pass over the rest. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_long_cuda_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_size_t const *candidate_order,
    sz_size_t *distances, sz_size_t distances_stride, sz_size_t bound, sz_ptr_t workspace,
    sz_levenshtein_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    sz_levenshtein_long_arguments_simt_t batch = {};
    batch.distances_stride = distances_stride, batch.bound = bound;
    sz_cptr_t const host = (sz_cptr_t)engine->tables.host, device = (sz_cptr_t)engine->tables.device;
    batch.query_order = (sz_u32_t const *)sz_advance_bytes_const_(device, (sz_cptr_t)head->order - host);
    batch.candidate_order = candidate_order;
    batch.query_offsets = (sz_size_t const *)sz_advance_bytes_const_(device, (sz_cptr_t)head->query_offsets - host);
    batch.query_text = device + (head->query_text - host);
    for (sz_size_t query_bucket = 0; query_bucket != sz_levenshtein_length_buckets_k; ++query_bucket) {
        sz_levenshtein_length_bucket_t const queries = head->long_buckets[query_bucket];
        if (!queries.count) continue;
        batch.tiled = sz_levenshtein_long_tiled_simt_(engine->symbol, queries.length_max);
        sz_status_t status = sz_success_k;
        if (batch.tiled)
            status = sz_levenshtein_long_pass_cuda_(
                engine, candidates, queries,
                sz_levenshtein_long_layout_simt_(queries, candidates->count, head->tiled_resident, sz_true_k), batch,
                distances, workspace, entry_points, stream);
        if (status == sz_success_k)
            status = sz_levenshtein_long_pass_cuda_(
                engine, candidates, queries,
                sz_levenshtein_long_layout_simt_(queries, candidates->count, head->long_resident, sz_false_k), batch,
                distances, workspace, entry_points, stream);
        if (status != sz_success_k) return status;
    }
    return sz_success_k;
}

/** Launches every short-query bucket's rung over @p candidates, one grid for the consecutive
 *  buckets sharing an entry point, the threaded rungs drawing them in @p candidate_order, or in the
 *  batch's own order where it is null. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_rounds_cuda_(sz_levenshtein_engine_t const *engine,
                                                           sz_strings_view_t const *candidates, sz_size_t *distances,
                                                           sz_size_t distances_stride, sz_size_t bound,
                                                           sz_size_t const *candidate_order,
                                                           sz_levenshtein_entry_points_cuda_t const *entry_points,
                                                           sz_stream_t stream) {
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    sz_levenshtein_engine_t const device = sz_levenshtein_engine_on_device_(engine);
    sz_u32_t const *const order = (sz_u32_t const *)sz_advance_bytes_const_(
        device.tables.host, (sz_cptr_t)head->order - (sz_cptr_t)engine->tables.host);
    for (sz_size_t bucket = 0, next = 0; bucket != head->buckets; bucket = next) {
        sz_bool_t const narrow = sz_levenshtein_narrow_cuda_(engine, bucket, candidates->count);
        void const *entry_point = sz_levenshtein_entry_point_cuda_(entry_points, engine->symbol, bucket);
        // Each row reads its own query's word count, so an entry point's buckets share one grid.
        sz_size_t per_block = head->per_block[bucket];
        for (next = bucket + 1; !narrow && next != head->buckets &&
                                sz_levenshtein_entry_point_cuda_(entry_points, engine->symbol, next) == entry_point;
             ++next)
            per_block = sz_max_of_two(per_block, head->per_block[next]);
        sz_size_t const first = head->bucket_offsets[bucket], last = head->bucket_offsets[next];
        if (first == last) continue;

        sz_size_t candidates_per_block = per_block * sz_levenshtein_warp_tile_rounds_cuda_k;
        if (narrow) {
            entry_point = entry_points->narrow[bucket];
            per_block = head->narrow_per_block[bucket];
            candidates_per_block = per_block * sz_levenshtein_warp_tile_rounds_cuda_k *
                                   sz_levenshtein_lanes_per_thread_cuda_(
                                       bucket == 0 ? sz_levenshtein_byte_lanes_symbols_max_cuda_k
                                                   : sz_levenshtein_short_lanes_symbols_max_cuda_k);
        }
        else if (sz_levenshtein_bucket_words_cuda_(bucket) >= sz_levenshtein_gpu_warp_words_min_k)
            candidates_per_block = per_block / sz_levenshtein_gpu_warp_lanes_k;
        sz_size_t const blocks = sz_size_divide_round_up(candidates->count, candidates_per_block);

        for (sz_size_t row = first; row < last; row += sz_levenshtein_gpu_grid_rows_max_k) {
            sz_size_t const rows = sz_min_of_two(last - row, (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
            sz_status_t const launched = sz_levenshtein_launch_cuda_(entry_point, blocks, rows, per_block, stream,
                                                                     device, order + row, *candidates, distances,
                                                                     distances_stride, bound, candidate_order);
            if (launched != sz_success_k) return launched;
        }
    }
    return sz_success_k;
}

/** Whether a round over @p candidates_count candidates launches a threaded rung, which draws
 *  them in the longest-first order. */
STRINGZILLA_INLINE sz_bool_t sz_levenshtein_threaded_cuda_(sz_levenshtein_engine_t const *engine,
                                                           sz_size_t candidates_count) {
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket)
        if (head->bucket_offsets[bucket] != head->bucket_offsets[bucket + 1] &&
            sz_levenshtein_bucket_words_cuda_(bucket) < sz_levenshtein_gpu_warp_words_min_k &&
            !sz_levenshtein_narrow_cuda_(engine, bucket, candidates_count))
            return sz_true_k;
    return sz_false_k;
}

/** Bytes a round over @p candidates_count candidates takes from the caller's workspace: the
 *  longest-first order, which @p order_bytes reports alone, then the long queries' scratch. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_workspace_cuda_(sz_levenshtein_engine_t const *engine,
                                                              sz_size_t candidates_count, sz_size_t *order_bytes,
                                                              sz_size_t *workspace_bytes) {
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    *order_bytes = 0, *workspace_bytes = 0;
    if (!candidates_count || !engine->count) return sz_success_k;
    sz_bool_t const long_queries = head->bucket_offsets[head->buckets] != engine->count ? sz_true_k : sz_false_k;
    if (long_queries && !head->long_resident) return sz_device_code_mismatch_k;
    if (candidates_count > 1 && (long_queries || sz_levenshtein_threaded_cuda_(engine, candidates_count))) {
        // The length keys' offsets scan in 32 bits.
        if (candidates_count > 0x7FFFFFFFu) return sz_unexpected_dimensions_k;
        *order_bytes = sz_levenshtein_align64_((sz_levenshtein_length_keys_simt_k + candidates_count) *
                                               sizeof(sz_size_t));
    }
    sz_size_t scratch_bytes = 0;
    for (sz_size_t bucket = 0; long_queries && bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        if (!head->long_buckets[bucket].count) continue;
        sz_levenshtein_length_bucket_t const queries = head->long_buckets[bucket];
        if (sz_levenshtein_long_tiled_simt_(engine->symbol, queries.length_max)) {
            if (!head->tiled_resident) return sz_device_code_mismatch_k;
            scratch_bytes = sz_max_of_two(
                scratch_bytes,
                sz_levenshtein_long_layout_simt_(queries, candidates_count, head->tiled_resident, sz_true_k).bytes);
        }
        scratch_bytes = sz_max_of_two(
            scratch_bytes,
            sz_levenshtein_long_layout_simt_(queries, candidates_count, head->long_resident, sz_false_k).bytes);
    }
    if (scratch_bytes > STRINGZILLA_SIZE_MAX - *order_bytes) return sz_unexpected_dimensions_k;
    *workspace_bytes = *order_bytes + scratch_bytes;
    return sz_success_k;
}

/** Enqueues one round over the tier's @p entry_points on the device the caller already made
 *  current, which is every step of @ref sz_levenshtein_distances_scoped_cuda_ without its scope:
 *  the longest-first order where a rung will draw through it, the short-query rungs, then the long
 *  queries, all in the caller's @p workspace . */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_cuda_(sz_levenshtein_engine_t const *engine,
                                                              sz_strings_view_t const *candidates, sz_size_t *distances,
                                                              sz_size_t distances_stride, sz_size_t bound,
                                                              void *workspace, sz_size_t workspace_bytes,
                                                              sz_levenshtein_entry_points_cuda_t const *entry_points,
                                                              sz_stream_t stream) {
    sz_size_t distances_stride_entries;
    sz_status_t status = sz_stride_entries_(distances_stride, sizeof(sz_size_t), candidates->count,
                                            &distances_stride_entries);
    if (status != sz_success_k) return status;
    if (candidates->count == 0 || engine->count == 0) return sz_success_k;
    if (engine->count > 1 &&
        distances_stride_entries > (STRINGZILLA_SIZE_MAX - candidates->count) / (engine->count - 1))
        return sz_unexpected_dimensions_k;
    if ((engine->count - 1) * distances_stride_entries + candidates->count > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t))
        return sz_unexpected_dimensions_k;

    if (!sz_memory_accessible_cuda_(engine->tables.device, engine->tables.bytes)) return sz_device_memory_mismatch_k;
    sz_size_t const distances_bytes = ((engine->count - 1) * distances_stride_entries + candidates->count) *
                                      sizeof(sz_size_t);
    if (!sz_memory_accessible_cuda_(distances, distances_bytes)) return sz_device_memory_mismatch_k;
    if (!sz_strings_accessible_cuda_(candidates)) return sz_device_memory_mismatch_k;

    sz_size_t order_bytes, required_bytes;
    status = sz_levenshtein_workspace_cuda_(engine, candidates->count, &order_bytes, &required_bytes);
    if (status != sz_success_k) return status;
    if (required_bytes && (!workspace || workspace_bytes < required_bytes)) return sz_unexpected_dimensions_k;
    if (required_bytes && !sz_memory_accessible_cuda_(workspace, workspace_bytes)) return sz_device_memory_mismatch_k;
    if (required_bytes && (sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;

    sz_size_t *candidate_order = STRINGZILLA_NULL;
    if (order_bytes) {
        status = sz_levenshtein_order_longest_cuda_(*candidates, (sz_size_t *)workspace, entry_points, stream);
        candidate_order = (sz_size_t *)workspace + sz_levenshtein_length_keys_simt_k;
    }
    if (status == sz_success_k)
        status = sz_levenshtein_rounds_cuda_(engine, candidates, distances, distances_stride_entries, bound,
                                             candidate_order, entry_points, stream);
    if (status != sz_success_k) return status;
    sz_levenshtein_head_cuda_t const *const head = (sz_levenshtein_head_cuda_t const *)engine->tables.host;
    if (head->bucket_offsets[head->buckets] == engine->count) return sz_success_k;
    return sz_levenshtein_long_cuda_(engine, candidates, candidate_order, distances, distances_stride_entries, bound,
                                     (sz_ptr_t)workspace + order_bytes, entry_points, stream);
}

/** Sizes a round's workspace on the device @p stream names, which must reach @p engine . */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_workspace_scoped_cuda_(sz_levenshtein_engine_t const *engine,
                                                                               sz_size_t candidates_count,
                                                                               sz_workspace_t *workspace,
                                                                               sz_stream_t stream) {
    int caller = 0;
    sz_size_t order_bytes, bytes;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_memory_accessible_cuda_(engine->tables.device, engine->tables.bytes)
                 ? sz_levenshtein_workspace_cuda_(engine, candidates_count, &order_bytes, &bytes)
                 : sz_device_memory_mismatch_k;
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_scoped_cuda_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_size_t *distances,
    sz_size_t distances_stride, sz_size_t bound, void *workspace, sz_size_t workspace_bytes,
    sz_levenshtein_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_levenshtein_distances_cuda_(engine, candidates, distances, distances_stride, bound, workspace,
                                            workspace_bytes, entry_points, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

#pragma endregion Myers Engine

#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_LEVENSHTEIN

/*  Threaded byte rung: one entry point per word count, each passing its own literal, so every query
 *  length gets its own register budget - thirty-eight registers at one word against ninety-six at
 *  sixteen, which one kernel for every word count would have to spend on every launch. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 1,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 2,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 3,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 4,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 5,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 6,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 7,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 8,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w9_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 9,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w10_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 10,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w11_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 11,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w12_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 12,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w13_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 13,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w14_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 14,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w15_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 15,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w16_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 16,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

/*  Threaded rune rung: one entry point per word count, for the reason the byte rung states: a word
 *  count the compiler cannot see spills the verticals to local memory. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 1,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 2,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 3,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 4,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 5,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 6,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 7,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 8,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w9_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 9,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w10_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 10,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w11_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 11,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w12_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 12,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w13_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 13,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w14_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 14,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w15_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 15,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w16_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 16,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

/*  Narrow byte rungs: one entry point per lane width, each passing its own literals, as a width the
 *  compiler cannot see turns the lane arrays into local memory. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_u8x4_cuda_kernel_(sz_levenshtein_engine_t engine, sz_u32_t const *order,
                                               sz_strings_view_t candidates, sz_size_t *distances,
                                               sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_lanes_simt_(engine, order, candidates, distances, distances_stride, bound, 8, 4);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_u16x2_cuda_kernel_(sz_levenshtein_engine_t engine, sz_u32_t const *order,
                                                sz_strings_view_t candidates, sz_size_t *distances,
                                                sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_lanes_simt_(engine, order, candidates, distances, distances_stride, bound, 16, 2);
}

/** @ref sz_levenshtein_masks_simt_ , one block per query. */
static __global__ void __launch_bounds__(sz_levenshtein_masks_threads_simt_k)
    sz_levenshtein_masks_cuda_kernel_(sz_levenshtein_engine_t engine, sz_string_view_t const *texts, sz_size_t first) {
    sz_levenshtein_masks_simt_(engine, texts, first);
}

/** @ref sz_levenshtein_length_counts_simt_ over a resident wave of blocks. */
static __global__ void __launch_bounds__(sz_levenshtein_length_keys_simt_k)
    sz_levenshtein_length_counts_cuda_kernel_(sz_strings_view_t candidates, sz_size_t *counts) {
    sz_levenshtein_length_counts_simt_(candidates, counts);
}

/** @ref sz_levenshtein_length_offsets_cuda_ in one block. */
static __global__ void __launch_bounds__(sz_levenshtein_length_keys_simt_k)
    sz_levenshtein_length_offsets_cuda_kernel_(sz_size_t *counts) {
    sz_levenshtein_length_offsets_cuda_(counts);
}

/** @ref sz_levenshtein_length_scatter_simt_ ranking a warp's lanes on one key with one atomic. */
static __global__ void __launch_bounds__(sz_levenshtein_length_keys_simt_k)
    sz_levenshtein_length_scatter_cuda_kernel_(sz_strings_view_t candidates, sz_size_t *cursors,
                                               sz_size_t *candidate_order) {
    sz_levenshtein_length_scatter_simt_(candidates, cursors, candidate_order, sz_u32_increment_cuda_);
}

/** @ref sz_levenshtein_long_simt_ , one thread per pair. */
static __global__ void __launch_bounds__(sz_levenshtein_long_threads_simt_k)
    sz_levenshtein_long_cuda_kernel_(sz_levenshtein_engine_t engine, sz_strings_view_t candidates, sz_size_t *distances,
                                     sz_ptr_t workspace, sz_levenshtein_long_arguments_simt_t batch) {
    sz_levenshtein_long_simt_(engine, candidates, distances, workspace, batch);
}

/*  Warped byte rung: one entry point per words-per-lane. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 1,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 2,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 3,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 4,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 5,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 6,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 7,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 8,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

/*  Warped rune rung: one entry point per words-per-lane. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 1,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 2,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 3,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 4,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 5,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 6,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 7,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 8,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__
__launch_bounds__(sz_levenshtein_tiled_threads_per_block_cuda_k) void sz_levenshtein_tiled_batch_cuda_kernel_(
    sz_levenshtein_engine_t engine, sz_strings_view_t candidates, sz_size_t *distances, sz_ptr_t workspace,
    sz_levenshtein_long_arguments_simt_t batch) {
    sz_levenshtein_tiled_batch_simt_(engine, candidates, distances, workspace, batch, sz_levenshtein_lanes_simt_k,
                                     sz_shuffle_up_cuda_, sz_levenshtein_publish_cuda_, sz_levenshtein_await_cuda_);
}

/** The CUDA tier's entry points, whose blocks each run their own tile. */
static sz_levenshtein_entry_points_cuda_t const sz_levenshtein_entry_points_cuda_ = {
    {
        (void const *)sz_levenshtein_distances_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w8_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w9_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w10_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w11_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w12_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w13_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w14_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w15_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w16_cuda_kernel_,
    },
    {
        (void const *)sz_levenshtein_distances_utf8_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w8_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w9_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w10_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w11_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w12_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w13_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w14_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w15_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w16_cuda_kernel_,
    },
    {
        (void const *)sz_levenshtein_distances_warp_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w8_cuda_kernel_,
    },
    {
        (void const *)sz_levenshtein_distances_utf8_warp_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w8_cuda_kernel_,
    },
    (void const *)sz_levenshtein_tiled_batch_cuda_kernel_,
    {
        (void const *)sz_levenshtein_distances_u8x4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_u16x2_cuda_kernel_,
    },
    (void const *)sz_levenshtein_long_cuda_kernel_,
    (void const *)sz_levenshtein_masks_cuda_kernel_,
    (void const *)sz_levenshtein_length_counts_cuda_kernel_,
    (void const *)sz_levenshtein_length_offsets_cuda_kernel_,
    (void const *)sz_levenshtein_length_scatter_cuda_kernel_,
    sz_cap_cuda_k,
};

STRINGZILLA_API sz_status_t sz_levenshtein_engine_init_cuda(sz_levenshtein_engine_t *engine,
                                                            sz_strings_view_t const *queries,
                                                            sz_levenshtein_symbol_t symbol, sz_allocator_t *allocator,
                                                            sz_stream_t stream) {
    return sz_levenshtein_engine_init_scoped_cuda_(engine, queries, symbol, &sz_levenshtein_entry_points_cuda_,
                                                   allocator, stream);
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_workspace_cuda(sz_levenshtein_engine_t const *engine,
                                                                    sz_size_t candidates_count,
                                                                    sz_size_t candidates_bytes,
                                                                    sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    sz_unused_(candidates_bytes);
    return sz_levenshtein_distances_workspace_scoped_cuda_(engine, candidates_count, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_cuda(sz_levenshtein_engine_t const *engine,
                                                          sz_strings_view_t const *candidates,
                                                          sz_size_t const *symbol_counts, sz_size_t const *order,
                                                          sz_size_t bound, sz_size_t *distances,
                                                          sz_size_t distances_stride, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    sz_unused_(symbol_counts), sz_unused_(order);
    return sz_levenshtein_distances_scoped_cuda_(engine, candidates, distances, distances_stride, bound, workspace,
                                                 workspace_bytes, &sz_levenshtein_entry_points_cuda_, stream);
}
#endif // STRINGZILLA_FAMILY_LEVENSHTEIN

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_LEVENSHTEIN_CUDA_CUH_
