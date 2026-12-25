/**
 *  @file include/stringzilla/substrings/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA host side of multi-pattern search: the workspace a round runs out of, the launches
 *      that walk, cover, rewrite and score, and the @c _cuda exports, over the kernels of
 *      <tt>substrings/simt.cuh</tt>.
 *
 *  No compute verb joins the stream or allocates. Every size a launch needs is either fixed when
 *  the engine is built - the chunk and match budgets - or derived on the device from one the host
 *  never sees, and what a round discovered reaches the caller through the boundaries it writes and
 *  one overflow word, read after the caller's own join. When a round outruns its match budget the
 *  gather, the cover, the compaction and the boundaries kernel each retire at their first
 *  instruction, so an output never holds a truncated answer.
 *
 *  Everything but the exports serves the Hopper tier too, whose BM25 scoring walks each haystack
 *  the round's pairs table missed with a whole cluster of blocks where the batch holds fewer
 *  haystacks than resident blocks.
 *
 *  @sa include/stringzilla/substrings/simt.cuh
 *  @sa include/stringzilla/substrings/hopper.cuh
 *  @sa include/stringzilla/substrings/rocm.cuh
 */
#ifndef STRINGZILLA_SUBSTRINGS_CUDA_CUH_
#define STRINGZILLA_SUBSTRINGS_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"               // `sz_cluster_blocks_cuda_k`
#include "stringzilla/substrings/kernels.cuh" // `sz_substrings_walk_chunks_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Host Plumbing

/** Blocks one launch covers the device with, per multiprocessor, when the work is grid-strided. */
enum { sz_substrings_blocks_per_multiprocessor_cuda_k = 8 };

/** Whether the caller reads the emitted matches, or only the boundaries the sizing
 *  walk already scanned. */
typedef enum sz_substrings_matches_cuda_t {

    /** Counting under an overlapping policy: the scanned chunk slots are the whole answer. */
    sz_substrings_matches_unneeded_cuda_k = 0,

    /** Finding, rewriting, or any cover: the list has to exist before anything can read
     *  or thin it. */
    sz_substrings_matches_needed_cuda_k = 1,

    /** Marking under any policy: each chunk stops at its first match, and its slot says whether a
     *  match exists, which a cover never changes. */
    sz_substrings_matches_first_cuda_k = 2,
} sz_substrings_matches_cuda_t;

/** The kernels a tier's rounds launch, the blocks each cluster of its tile scans spans, and the
 *  capability its engines record. */
typedef struct sz_substrings_entry_points_cuda_t {

    /** Scans values in place, as @ref sz_substrings_scan_cuda_kernel_ does. */
    void const *scan;

    /** Scans chunk counts and keep flags in 32 bits, as
     *  @ref sz_substrings_scan_bounded_cuda_kernel_ does. */
    void const *scan_bounded;

    /** Scans the sizing walk's chunk slots, as @ref sz_substrings_scan_sized_cuda_kernel_ does. */
    void const *scan_sized;

    /** Scans each haystack's drift into its gap offsets, as
     *  @ref sz_substrings_rewrite_offsets_cuda_kernel_ does. */
    void const *rewrite_offsets;

    /** Writes how many chunks each haystack is cut into, as
     *  @ref sz_substrings_chunk_counts_cuda_kernel_ does. */
    void const *chunk_counts;

    /** Sizes the cased walk's matches per chunk, as @ref sz_substrings_walk_cased_cuda_kernel_
     *  does. */
    void const *walk_cased;

    /** Sizes the uncased walk's matches per chunk, as @ref sz_substrings_walk_uncased_cuda_kernel_
     *  does. */
    void const *walk_uncased;

    /** Stops each chunk of the cased walk at its first match, as
     *  @ref sz_substrings_mark_cased_cuda_kernel_ does. */
    void const *mark_cased;

    /** Stops each chunk of the uncased walk at its first match, as
     *  @ref sz_substrings_mark_uncased_cuda_kernel_ does. */
    void const *mark_uncased;

    /** Sizes the cased walk's matches per chunk, keeping them, as
     *  @ref sz_substrings_keep_cased_cuda_kernel_ does. */
    void const *keep_cased;

    /** Sizes the uncased walk's matches per chunk, keeping them, as
     *  @ref sz_substrings_keep_uncased_cuda_kernel_ does. */
    void const *keep_uncased;

    /** Writes every kept or spilled match at its chunk's scanned offset, as
     *  @ref sz_substrings_gather_cuda_kernel_ does. */
    void const *gather;

    /** Links every match to its successor, as @ref sz_substrings_link_cuda_kernel_ does. */
    void const *link;

    /** Doubles the jumps between chosen matches for one round, as
     *  @ref sz_substrings_double_cuda_kernel_ does. */
    void const *jumps_double;

    /** Gathers the surviving matches into their scanned slots, as
     *  @ref sz_substrings_compact_cuda_kernel_ does. */
    void const *compact;

    /** Maps each haystack's match range onto its boundaries, as
     *  @ref sz_substrings_haystack_offsets_cuda_kernel_ does. */
    void const *haystack_offsets;

    /** Writes how many matches each haystack owns, as @ref sz_substrings_counts_cuda_kernel_
     *  does. */
    void const *counts;

    /** Copies the surviving matches into the caller's array, as
     *  @ref sz_substrings_store_matches_cuda_kernel_ does. */
    void const *store_matches;

    /** Copies the rewritten target, one output tile per block, as
     *  @ref sz_substrings_rewrite_copy_cuda_kernel_ does. */
    void const *rewrite_copy;

    /** Marks whether each haystack's boundaries enclose a match, as
     *  @ref sz_substrings_contains_cuda_kernel_ does. */
    void const *contains;

    /** Tallies the cased walk's pairs for a scoring round, as
     *  @ref sz_substrings_pairs_cased_cuda_kernel_ does. */
    void const *pairs_cased;

    /** Tallies the uncased walk's pairs for a scoring round, as
     *  @ref sz_substrings_pairs_uncased_cuda_kernel_ does. */
    void const *pairs_uncased;

    /** Adds the term of every seated pair into its haystack's sum, as
     *  @ref sz_substrings_bm25_pairs_cuda_kernel_ does. */
    void const *bm25_pairs;

    /** Scores every haystack the pairs table did not hold whole, as
     *  @ref sz_substrings_bm25_cuda_kernel_ does. */
    void const *bm25;

    /** Blocks each cluster of the tile scans spans, one where they launch without clusters. */
    sz_size_t cluster_blocks;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_substrings_entry_points_cuda_t;

/** The walk kernel of @p engine's case sensitivity, the one keeping matches when @p keeping. */
STRINGZILLA_INLINE void const *sz_substrings_walk_kernel_cuda_(sz_substrings_engine_t const *engine, sz_bool_t keeping,
                                                               sz_substrings_entry_points_cuda_t const *entry_points) {
    if (engine->case_sensitivity == sz_uncased_k)
        return keeping ? entry_points->keep_uncased : entry_points->walk_uncased;
    return keeping ? entry_points->keep_cased : entry_points->walk_cased;
}

/** The walk kernel of @p engine's case sensitivity that stops each chunk at its first match. */
STRINGZILLA_INLINE void const *sz_substrings_mark_kernel_cuda_(sz_substrings_engine_t const *engine,
                                                               sz_substrings_entry_points_cuda_t const *entry_points) {
    return engine->case_sensitivity == sz_uncased_k ? entry_points->mark_uncased : entry_points->mark_cased;
}

/** The walk kernel of @p engine's case sensitivity that tallies a scoring round's pairs. */
STRINGZILLA_INLINE void const *sz_substrings_pairs_kernel_cuda_(sz_substrings_engine_t const *engine,
                                                                sz_substrings_entry_points_cuda_t const *entry_points) {
    return engine->case_sensitivity == sz_uncased_k ? entry_points->pairs_uncased : entry_points->pairs_cased;
}

/** Words of the acceptance bitmap, one bit per double-array slot. */
STRINGZILLA_CONSTEXPR sz_size_t sz_substrings_accepts_words_cuda_(sz_substrings_engine_t const *engine) {
    return sz_size_divide_round_up(engine->slots_count, 32);
}

/** Multiprocessors on the current device, or one when the driver will not say, since chunk widths
 *  divide by what this scales. */
STRINGZILLA_INLINE sz_size_t sz_substrings_multiprocessors_cuda_(void) {
    sz_size_t const multiprocessors = sz_device_multiprocessors_cuda_();
    return sz_max_of_two(multiprocessors, (sz_size_t)1);
}

/** Blocks of @p kernel this device holds resident per multiprocessor at @p shared_bytes
 *  of dynamic shared, and never fewer than one. */
STRINGZILLA_INLINE sz_size_t sz_substrings_resident_blocks_cuda_(void const *kernel, sz_size_t shared_bytes) {
    sz_size_t const blocks = sz_resident_blocks_cuda_(kernel, sz_substrings_threads_per_block_simt_k, shared_bytes);
    return sz_max_of_two(blocks, (sz_size_t)1);
}

/** Threads the walk keeps resident across the whole device, which is what a chunk width
 *  is derived from. */
STRINGZILLA_INLINE sz_size_t sz_substrings_resident_threads_cuda_(void const *kernel, sz_size_t shared_bytes) {
    return sz_substrings_multiprocessors_cuda_() * sz_substrings_resident_blocks_cuda_(kernel, shared_bytes) *
           sz_substrings_threads_per_block_simt_k;
}

/**
 *  @brief Grid for a grid-strided kernel over @p items, covering the device without
 *      exceeding the work.
 *
 *  Capped at what @p kernel actually keeps resident rather than at a fixed
 *  blocks-per-multiprocessor guess, since a kernel's residency moves with its registers and its
 *  dynamic shared memory.
 */
STRINGZILLA_INLINE unsigned sz_substrings_grid_for_cuda_(void const *kernel, sz_size_t shared_bytes, sz_size_t items) {
    sz_size_t blocks = sz_size_divide_round_up(items, sz_substrings_threads_per_block_simt_k);
    sz_size_t const covering = sz_substrings_multiprocessors_cuda_() *
                               sz_substrings_resident_blocks_cuda_(kernel, shared_bytes);
    if (blocks == 0) blocks = 1;
    return (unsigned)sz_min_of_two(blocks, covering);
}

/** Grid for the flat helper kernels, none of which takes dynamic shared memory. */
STRINGZILLA_INLINE unsigned sz_substrings_grid_cuda_(sz_size_t items) {
    sz_size_t blocks = sz_size_divide_round_up(items, sz_substrings_threads_per_block_simt_k);
    sz_size_t const covering = sz_substrings_multiprocessors_cuda_() * sz_substrings_blocks_per_multiprocessor_cuda_k;
    if (blocks == 0) blocks = 1;
    return (unsigned)sz_min_of_two(blocks, covering);
}

/** Launches @p kernel over @p blocks blocks of the tier's fixed block size, on @p stream. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_cuda_(void const *kernel, unsigned blocks, void **arguments,
                                                          sz_size_t shared_bytes, sz_stream_t stream) {
    dim3 grid, block;
    grid.x = blocks, grid.y = 1, grid.z = 1;
    block.x = sz_substrings_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_cuda_(kernel, grid, block, arguments, shared_bytes, stream);
}

/** Launches the scan @p kernel over @p tiles tiles, in clusters of @p cluster_blocks blocks, the
 *  grid rounded up to whole clusters. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_scan_cuda_(void const *kernel, sz_size_t tiles,
                                                               sz_size_t cluster_blocks, void **arguments,
                                                               sz_stream_t stream) {
    dim3 grid, block;
    grid.x = (unsigned)(sz_size_divide_round_up(tiles, cluster_blocks) * cluster_blocks), grid.y = 1, grid.z = 1;
    block.x = sz_substrings_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_clustered_cuda_(kernel, grid, block, arguments, 0, cluster_blocks, stream);
}

/** Tiles the tier's fixed block size covers @p count elements in. */
STRINGZILLA_INLINE sz_size_t sz_substrings_tiles_cuda_(sz_size_t count) {
    return sz_size_divide_round_up(count, sz_substrings_threads_per_block_simt_k);
}

/** How many hot rows a kernel may stage in shared memory. */
typedef enum sz_substrings_staging_cuda_t {

    /** All of the hot tier or none of it: the walk pays no bounds test for a prefix
     *  most steps miss. */
    sz_substrings_stage_whole_cuda_k = 0,

    /** The longest prefix that fits beside the reservation, for a kernel that shares
     *  its memory anyway. */
    sz_substrings_stage_prefix_cuda_k = 1,
} sz_substrings_staging_cuda_t;

/**
 *  @brief Hot rows one block of @p kernel stages beside @p reserved_bytes of its own
 *      dynamic shared memory.
 *
 *  Rows are staged only while they displace no resident block: the walk is latency-bound, so
 *  warps are worth more than rows. The ceiling is the block's default, since raising it
 *  needs @c cudaFuncSetAttribute per kernel, and a launch asking for more than the default
 *  is rejected outright.
 */
STRINGZILLA_INLINE sz_u32_t sz_substrings_staged_rows_cuda_(sz_substrings_engine_t const *engine, void const *kernel,
                                                            sz_size_t reserved_bytes,
                                                            sz_substrings_staging_cuda_t staging) {
    sz_size_t const row_bytes = engine->classes_count * sizeof(sz_u32_t);
    sz_size_t const unstaged_blocks = sz_substrings_resident_blocks_cuda_(kernel, reserved_bytes);
    sz_size_t const ceiling = sz_device_shared_bytes_per_block_cuda_();
    sz_size_t fitting, low, high;
    if (!engine->hot_count) return 0;
    if (reserved_bytes >= ceiling) return 0;
    fitting = sz_min_of_two((ceiling - reserved_bytes) / row_bytes, (sz_size_t)engine->hot_count);
    if (staging == sz_substrings_stage_whole_cuda_k) {
        if (fitting < engine->hot_count) return 0;
        return sz_substrings_resident_blocks_cuda_(kernel, reserved_bytes + fitting * row_bytes) < unstaged_blocks
                   ? 0
                   : engine->hot_count;
    }
    // The longest prefix keeping the block count, found by bisection since residency falls monotonically.
    low = 0, high = fitting;
    while (low < high) {
        sz_size_t const middle = low + sz_size_divide_round_up(high - low, 2);
        if (sz_substrings_resident_blocks_cuda_(kernel, reserved_bytes + middle * row_bytes) < unstaged_blocks)
            high = middle - 1;
        else low = middle;
    }
    return (sz_u32_t)low;
}

/** Hot rows this tier's walk stages, which fixes both its shared memory and its residency. */
STRINGZILLA_INLINE sz_u32_t sz_substrings_walk_rows_cuda_(sz_substrings_engine_t const *engine,
                                                          sz_substrings_entry_points_cuda_t const *entry_points) {
    return sz_substrings_staged_rows_cuda_(engine, sz_substrings_walk_kernel_cuda_(engine, sz_false_k, entry_points), 0,
                                           sz_substrings_stage_whole_cuda_k);
}

/**
 *  @brief Global tally rows a hashed BM25 launch may spill into, which is zero for a direct one.
 *
 *  Occupancy is measured without the shared memory the launch will actually reserve, so the
 *  count is an upper bound on the blocks any later round can run - the one property a workspace
 *  sized once needs.
 */
STRINGZILLA_INLINE sz_size_t sz_substrings_bm25_rows_cuda_(sz_substrings_engine_t const *engine,
                                                           sz_substrings_entry_points_cuda_t const *entry_points) {
    if (engine->needles_count <= (sz_u32_t)sz_substrings_tally_slots_simt_k) return 0;
    return sz_substrings_multiprocessors_cuda_() * sz_substrings_resident_blocks_cuda_(entry_points->bm25, 0);
}

/**
 *  @brief Byte offsets of the workspace every device round runs out of.
 *
 *  Everything past the boundaries is sized by the engine's budgets rather than by what a round
 *  discovers, so no launch waits on a count to reach the host first.
 */
typedef struct sz_substrings_arena_cuda_t {

    /** Offset of the matches the sizing walk found, before any cover. */
    sz_size_t found;

    /** Offset of the matches past the budget, on which every later launch retires. */
    sz_size_t exhausted;

    /** Offset of the @b [haystacks + 1] exclusive chunk boundaries, per haystack. */
    sz_size_t chunk_offsets;

    /** Offset of the @b [haystacks + 1] boundaries of the reported matches, per haystack. */
    sz_size_t haystack_offsets;

    /** Offset of the @b [slots_count] per-chunk counts, which the scan turns
     *  into output offsets. */
    sz_size_t chunk_slots;

    /** Offset of the one slot every scan takes its tickets from. */
    sz_size_t scan_chain;

    /** Offset of the two buffers of @c sz_chain_tiles_max_k words scans publish their tile totals
     *  through. */
    sz_size_t scan_states;

    /** Offset of the counter of matches the sizing walk spilled. */
    sz_size_t spilled;

    /** Offset of the @b [slots_count] chunks' first matches the sizing walk keeps, three words per
     *  kept match. */
    sz_size_t kept;

    /** Offset of the @b [matches_budget] matches past what their chunks keep. */
    sz_size_t spills;

    /** Offset of the @b [matches_budget] emitted matches, before any cover thins them. */
    sz_size_t emitted;

    /** Offset of the cover's survivors, equal to @c emitted when no cover runs. */
    sz_size_t reported;

    /** Offset of the @b [matches_budget + 1] scanned keep flags, unallocated without a cover. */
    sz_size_t keep_offsets;

    /** Offset of the @b [matches_budget] rewrite drifts, unallocated without a cover. */
    sz_size_t gap_offsets;

    /** Offsets of the @b [matches_budget] successor jumps a cover doubles, and of their second
     *  buffer, unallocated without a cover. */
    sz_size_t jumps, doubled;

    /** Offset of the scoring rounds' pairs table, @b [pairs_capacity] keys then as many counts,
     *  zeroed by each scoring round. */
    sz_size_t pairs;

    /** Slots in the pairs table, a few per budgeted match. */
    sz_size_t pairs_capacity;

    /** Offset of the hashed BM25 tally rows, unallocated for a vocabulary a block's
     *  own table holds. */
    sz_size_t overflow_rows;

    /** Entries of @c chunk_slots, which bounds the chunk count by construction rather
     *  than by hope. */
    sz_size_t slots_count;

    /** Rows at @c overflow_rows, which caps how many blocks a hashed BM25 launch may run. */
    sz_size_t overflow_count;

    /** Bytes the whole workspace takes. */
    sz_size_t total;
} sz_substrings_arena_cuda_t;

/** Lays the device workspace out for one round over @p haystacks_count texts. */
STRINGZILLA_INLINE sz_substrings_arena_cuda_t sz_substrings_arena_cuda_(
    sz_substrings_engine_t const *engine, sz_size_t haystacks_count,
    sz_substrings_entry_points_cuda_t const *entry_points) {
    sz_size_t const boundaries = haystacks_count + 1;
    sz_size_t const matches = engine->matches_budget;
    sz_size_t const match_bytes = matches * sizeof(sz_match_t);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k);
    sz_substrings_arena_cuda_t arena;
    // A chunk is at least the corpus over the budget wide, so the corpus contributes at most `chunk_budget`
    // chunks and each haystack's own remainder at most one more.
    arena.slots_count = engine->chunk_budget + haystacks_count + 1;
    // The chunk counts scan in 32 bits, which the round's chunks bound.
    sz_assert_(arena.slots_count <= 0x7FFFFFFFull);
    arena.overflow_count = sz_substrings_bm25_rows_cuda_(engine, entry_points);
    arena.found = 0;
    arena.exhausted = arena.found + sizeof(sz_size_t);
    arena.chunk_offsets = arena.exhausted + sizeof(sz_size_t);
    arena.haystack_offsets = arena.chunk_offsets + boundaries * sizeof(sz_size_t);
    arena.chunk_slots = arena.haystack_offsets + boundaries * sizeof(sz_size_t);
    arena.scan_chain = arena.chunk_slots + arena.slots_count * sizeof(sz_size_t);
    arena.scan_states = arena.scan_chain + sizeof(sz_size_t);
    arena.spilled = arena.scan_states + 2 * sz_chain_tiles_max_k * sizeof(sz_u64_t);
    arena.kept = arena.spilled + sizeof(sz_size_t);
    arena.spills = arena.kept + arena.slots_count * sz_substrings_kept_matches_simt_k * 3 * sizeof(sz_u32_t);
    arena.emitted = arena.spills + matches * sizeof(sz_substrings_spill_simt_t);
    arena.reported = arena.emitted + match_bytes;
    arena.keep_offsets = arena.reported + (covering ? match_bytes : 0);
    arena.gap_offsets = arena.keep_offsets + (covering ? (matches + 1) * sizeof(sz_size_t) : 0);
    arena.jumps = arena.gap_offsets + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.doubled = arena.jumps + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.pairs = arena.doubled + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.pairs_capacity = matches * sz_substrings_pairs_per_match_simt_k;
    arena.overflow_rows = arena.pairs + arena.pairs_capacity * (sizeof(sz_u64_t) + sizeof(sz_u32_t));
    arena.total = arena.overflow_rows + arena.overflow_count * engine->needles_count * sizeof(sz_u32_t);
    return arena;
}

/** What one round's launches read out of the workspace, every pointer of it device-resident. */
typedef struct sz_substrings_round_cuda_t {

    /** The matches the sizing walk found, and how many of them the budget could not hold. */
    sz_size_t *found, *exhausted;

    /** The @b [haystacks + 1] exclusive chunk boundaries. */
    sz_size_t *chunk_offsets;

    /** The @b [haystacks + 1] boundaries of the reported matches, which a verb may redirect
     *  to its output. */
    sz_size_t *haystack_offsets;

    /** One slot per chunk: its match count from the sizing pass, then its
     *  exclusive output offset. */
    sz_size_t *chunk_slots;

    /** The slot every scan takes its tickets from, zero between scans. */
    sz_size_t *scan_chain;

    /** Two buffers of one word per tile, each scan publishing through one and zeroing the other,
     *  which the next scan takes. */
    sz_u64_t *scan_states;

    /** Scans the round has launched, whose parity picks the next one's buffer. */
    sz_size_t scans;

    /** The chunks' first matches the sizing walk keeps, the rest it spills, and their count. */
    sz_u32_t *kept;
    sz_substrings_spill_simt_t *spills;
    sz_size_t *spilled;

    /** Every emitted match, before any cover thins them. */
    sz_match_t *emitted;

    /** The matches a cover kept, which is @c emitted itself when no cover ran. */
    sz_match_t *reported;

    /** The scanned keep flags, or @c STRINGZILLA_NULL when every match is reported. */
    sz_size_t *keep_offsets;

    /** One rewrite drift per reported match, or @c STRINGZILLA_NULL when no rewrite can run. */
    sz_size_t *gap_offsets;

    /** Each emitted match's successor, and the buffer its doubling writes, or @c STRINGZILLA_NULL
     *  without a cover. */
    sz_size_t *jumps, *doubled;

    /** Entries of @c chunk_slots, which bound the walks' grids and the scan of their slots. */
    sz_size_t slots_count;
} sz_substrings_round_cuda_t;

/** Binds one round's pointers onto the caller's @p workspace, which a compute verb does
 *  before it launches. */
STRINGZILLA_INLINE void sz_substrings_round_bind_cuda_(sz_substrings_engine_t const *engine, void *workspace,
                                                       sz_size_t haystacks_count, sz_substrings_round_cuda_t *round,
                                                       sz_substrings_entry_points_cuda_t const *entry_points) {
    sz_substrings_arena_cuda_t const arena = sz_substrings_arena_cuda_(engine, haystacks_count, entry_points);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k);
    sz_ptr_t const block = (sz_ptr_t)workspace;
    round->found = (sz_size_t *)sz_advance_bytes_(block, arena.found);
    round->exhausted = (sz_size_t *)sz_advance_bytes_(block, arena.exhausted);
    round->chunk_offsets = (sz_size_t *)sz_advance_bytes_(block, arena.chunk_offsets);
    round->haystack_offsets = (sz_size_t *)sz_advance_bytes_(block, arena.haystack_offsets);
    round->chunk_slots = (sz_size_t *)sz_advance_bytes_(block, arena.chunk_slots);
    round->scan_chain = (sz_size_t *)sz_advance_bytes_(block, arena.scan_chain);
    round->scan_states = (sz_u64_t *)sz_advance_bytes_(block, arena.scan_states);
    round->scans = 0;
    round->kept = (sz_u32_t *)sz_advance_bytes_(block, arena.kept);
    round->spills = (sz_substrings_spill_simt_t *)sz_advance_bytes_(block, arena.spills);
    round->spilled = (sz_size_t *)sz_advance_bytes_(block, arena.spilled);
    round->emitted = (sz_match_t *)sz_advance_bytes_(block, arena.emitted);
    round->reported = covering ? (sz_match_t *)sz_advance_bytes_(block, arena.reported) : round->emitted;
    round->keep_offsets = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.keep_offsets) : STRINGZILLA_NULL;
    round->gap_offsets = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.gap_offsets) : STRINGZILLA_NULL;
    round->jumps = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.jumps) : STRINGZILLA_NULL;
    round->doubled = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.doubled) : STRINGZILLA_NULL;
    round->slots_count = arena.slots_count;
}

/**
 *  @brief Turns @p values into its own exclusive prefix sum, leaving the grand total
 *      in @c values[count].
 *  @param[in] live How many leading values the device wrote, scanned with one more slot for their
 *      total, or @c STRINGZILLA_NULL to scan all @p count; the grid covers @p count either way.
 *  @param[in] kernel The tier's bounded scan where every step fits 32 bits, else its plain one.
 *  @param[in] cluster_blocks Blocks each of the tier's scan clusters spans.
 *
 *  One launch: each tile sums itself, publishes its total, and looks back over the totals before
 *  it, so no tile waits for its predecessors to finish one at a time.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_scan_cuda_(sz_size_t *values, sz_size_t count, sz_size_t const *live,
                                                        void const *kernel, sz_size_t cluster_blocks,
                                                        sz_substrings_round_cuda_t *round, sz_stream_t stream) {
    sz_size_t const tiles = sz_min_of_two(sz_substrings_tiles_cuda_(count), (sz_size_t)sz_chain_tiles_max_k);
    sz_u64_t *states = round->scan_states + (round->scans & 1) * sz_chain_tiles_max_k;
    sz_u64_t *stale = round->scan_states + (~round->scans & 1) * sz_chain_tiles_max_k;
    sz_size_t counted = count;
    sz_size_t elements_per_tile;
    void *arguments[7];
    if (!count) return sz_success_k;
    ++round->scans;
    elements_per_tile = sz_size_divide_round_up(count, tiles);
    arguments[0] = &values, arguments[1] = &counted, arguments[2] = &live, arguments[3] = &elements_per_tile;
    arguments[4] = &round->scan_chain, arguments[5] = &states, arguments[6] = &stale;
    return sz_substrings_launch_scan_cuda_(kernel, tiles, cluster_blocks, arguments, stream);
}

/** Scans the sizing walk's @p chunk_slots as @ref sz_substrings_scan_cuda_ does, as far as the
 *  round's @p chunks_count, its last tile then publishing what the walk found, whether it fit
 *  @p matches_budget, and into @p overflow, when given, by how much it did not. */
STRINGZILLA_INLINE sz_status_t sz_substrings_scan_sized_cuda_(
    sz_size_t *chunk_slots, sz_size_t count, sz_size_t const *chunks_count, sz_substrings_round_cuda_t *round,
    sz_size_t matches_budget, sz_bool_t emitting, sz_size_t *overflow,
    sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_size_t const tiles = sz_min_of_two(sz_substrings_tiles_cuda_(count), (sz_size_t)sz_chain_tiles_max_k);
    sz_u64_t *states = round->scan_states + (round->scans & 1) * sz_chain_tiles_max_k;
    sz_u64_t *stale = round->scan_states + (~round->scans & 1) * sz_chain_tiles_max_k;
    sz_size_t elements_per_tile = sz_size_divide_round_up(count, tiles);
    void *arguments[] = {&chunk_slots,      &count,   &chunks_count,   &elements_per_tile, &round->scan_chain,
                         &states,           &stale,   &matches_budget, &emitting,          &round->found,
                         &round->exhausted, &overflow};
    ++round->scans;
    return sz_substrings_launch_scan_cuda_(entry_points->scan_sized, tiles, entry_points->cluster_blocks, arguments,
                                           stream);
}

/** Bytes of the workspace a round over @p haystacks_count texts takes, refusing more haystacks
 *  than the engine's budget. */
STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_cuda_(sz_substrings_engine_t const *engine,
                                                             sz_size_t haystacks_count, sz_size_t *workspace_bytes,
                                                             sz_substrings_entry_points_cuda_t const *entry_points) {
    if (haystacks_count > engine->haystacks_budget) return sz_unexpected_dimensions_k;
    *workspace_bytes = sz_substrings_arena_cuda_(engine, haystacks_count, entry_points).total;
    return sz_success_k;
}

/** Refuses a round over @p haystacks_count texts a @p workspace cannot hold, or the device cannot
 *  reach, before any launch. */
STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_check_cuda_(
    sz_substrings_engine_t const *engine, sz_size_t haystacks_count, void *workspace, sz_size_t workspace_bytes,
    sz_substrings_entry_points_cuda_t const *entry_points) {
    sz_size_t required_bytes;
    sz_status_t const status = sz_substrings_workspace_cuda_(engine, haystacks_count, &required_bytes, entry_points);
    if (status != sz_success_k) return status;
    if (!workspace || workspace_bytes < required_bytes) return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_cuda_(workspace, workspace_bytes)) return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

/** Zeroes everything a round reads before it writes: the found and exhausted words, the counters
 *  and the boundaries. */
STRINGZILLA_INLINE sz_status_t sz_substrings_arena_clear_cuda_(sz_substrings_engine_t const *engine, void *workspace,
                                                               sz_size_t haystacks_count,
                                                               sz_substrings_entry_points_cuda_t const *entry_points,
                                                               sz_stream_t stream) {
    sz_substrings_arena_cuda_t const arena = sz_substrings_arena_cuda_(engine, haystacks_count, entry_points);
    // The head only, so no round pays a memset proportional to a budget it did not spend.
    return sz_fill_cuda_((sz_ptr_t)workspace + arena.found, arena.kept - arena.found, 0, stream);
}

/**
 *  @brief Walks every chunk and settles the cover, leaving @p round holding what the verbs read.
 *
 *  Every size this needs is either fixed at construction or derived on the device from one the host
 *  never sees, so the whole pass enqueues without a single join: the corpus total feeds a chunk
 *  width the device computes, the chunk count is bounded by the engine's own budget, and the
 *  emitted count reaches the later launches through the workspace, not through a copy back.
 *
 *  @param[in] wanted Whether the caller reads the matches, since an overlapping count answers from
 *      the boundaries its sizing walk already scanned and never touches the match buffers at all,
 *      nor does marking, under any policy.
 *  @param[out] haystack_offsets Where the per-haystack boundaries land, or @c STRINGZILLA_NULL to
 *      leave them in the workspace, as every verb but @ref sz_substrings_find_scoped_cuda_ does.
 *  @param[out] overflow The caller's overflow word, or @c STRINGZILLA_NULL for a verb with none.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_walk_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_substrings_matches_cuda_t wanted,
    sz_size_t *haystack_offsets, sz_size_t *overflow, void *workspace, sz_substrings_round_cuda_t *round,
    sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_u32_t staged_rows = sz_substrings_walk_rows_cuda_(engine, entry_points);
    sz_size_t const staged_bytes = (sz_size_t)staged_rows * engine->classes_count * sizeof(sz_u32_t);
    sz_size_t boundaries = haystacks->count + 1;
    sz_bool_t const marking = (sz_bool_t)(wanted == sz_substrings_matches_first_cuda_k);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k && !marking);
    // A cover is decided between matches, so counting one costs what finding one costs; only an
    // overlapping count can answer from the boundaries its sizing walk already scanned.
    sz_bool_t emitting = (sz_bool_t)(covering || wanted == sz_substrings_matches_needed_cuda_k);
    void const *const walk = marking ? sz_substrings_mark_kernel_cuda_(engine, entry_points)
                                     : sz_substrings_walk_kernel_cuda_(engine, emitting, entry_points);
    sz_size_t matches_budget = engine->matches_budget;
    sz_size_t longest = engine->max_source_match_bytes;
    sz_substrings_overlap_policy_t overlap_policy = engine->overlap_policy;
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_substrings_engine_t launched_engine = sz_substrings_engine_on_device_(engine);
    void *arguments[10];
    sz_status_t status;
    sz_substrings_round_bind_cuda_(engine, workspace, haystacks->count, round, entry_points);
    if (haystack_offsets) round->haystack_offsets = haystack_offsets;
    status = sz_substrings_arena_clear_cuda_(engine, workspace, haystacks->count, entry_points, stream);

    // Round one: how many chunks each haystack owns, scanned into the range that haystack's chunks take.
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = &round->chunk_offsets;
        status = sz_substrings_launch_cuda_(entry_points->chunk_counts, sz_substrings_grid_cuda_(haystacks->count),
                                            arguments, 0, stream);
    }
    if (status == sz_success_k)
        status = sz_substrings_scan_cuda_(round->chunk_offsets, boundaries, STRINGZILLA_NULL,
                                          entry_points->scan_bounded, entry_points->cluster_blocks, round, stream);

    // Round two: the sizing walk, launched against the chunk budget rather than a discovered chunk count.
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &staged_rows, arguments[2] = &launched_haystacks;
        arguments[3] = &round->chunk_offsets, arguments[4] = &round->chunk_slots, arguments[5] = &round->slots_count;
        arguments[6] = &round->kept, arguments[7] = &round->spills, arguments[8] = &round->spilled;
        arguments[9] = &matches_budget;
        status = sz_substrings_launch_cuda_(walk, sz_substrings_grid_for_cuda_(walk, staged_bytes, round->slots_count),
                                            arguments, staged_bytes, stream);
    }
    if (status == sz_success_k)
        status = sz_substrings_scan_sized_cuda_(round->chunk_slots, round->slots_count,
                                                round->chunk_offsets + haystacks->count, round, matches_budget,
                                                emitting, overflow, entry_points, stream);

    // Round three: the gather of the kept matches, the cover over them, and the per-haystack
    // boundaries both feed. Each retires at its first instruction when the walk outran the budget.
    if (status == sz_success_k && emitting) {
        arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = &round->chunk_offsets;
        arguments[3] = &round->exhausted, arguments[4] = &round->chunk_slots, arguments[5] = &round->slots_count;
        arguments[6] = &round->kept, arguments[7] = &round->spills, arguments[8] = &round->spilled;
        arguments[9] = &round->emitted;
        status = sz_substrings_launch_cuda_(entry_points->gather, sz_substrings_grid_cuda_(round->slots_count),
                                            arguments, 0, stream);
    }
    if (status == sz_success_k && covering) {
        sz_size_t *jumps = round->jumps, *doubled = round->doubled, reach;
        // The link marks only each haystack's first kept match,
        // and the doubling only what the chain reaches.
        status = sz_fill_cuda_(round->keep_offsets, (matches_budget + 1) * sizeof(sz_size_t), 0, stream);
        if (status == sz_success_k) {
            arguments[0] = &round->emitted, arguments[1] = &round->found, arguments[2] = &round->exhausted;
            arguments[3] = &longest, arguments[4] = &overlap_policy, arguments[5] = &jumps;
            arguments[6] = &round->keep_offsets;
            status = sz_substrings_launch_cuda_(entry_points->link, sz_substrings_grid_cuda_(matches_budget), arguments,
                                                0, stream);
        }
        // A chain holds at most the budget's matches; each round multiplies how far a mark reaches.
        for (reach = 1; status == sz_success_k && reach < matches_budget; reach *= sz_substrings_round_hops_simt_k) {
            sz_size_t *const swapped = jumps;
            arguments[0] = &round->found, arguments[1] = &round->exhausted, arguments[2] = &jumps;
            arguments[3] = &doubled, arguments[4] = &round->keep_offsets;
            status = sz_substrings_launch_cuda_(entry_points->jumps_double, sz_substrings_grid_cuda_(matches_budget),
                                                arguments, 0, stream);
            jumps = doubled, doubled = swapped;
        }
        if (status == sz_success_k)
            status = sz_substrings_scan_cuda_(round->keep_offsets, matches_budget + 1, round->found,
                                              entry_points->scan_bounded, entry_points->cluster_blocks, round, stream);
        if (status == sz_success_k) {
            arguments[0] = &round->emitted, arguments[1] = &round->found, arguments[2] = &round->exhausted;
            arguments[3] = &round->keep_offsets, arguments[4] = &round->reported;
            status = sz_substrings_launch_cuda_(entry_points->compact, sz_substrings_grid_cuda_(matches_budget),
                                                arguments, 0, stream);
        }
    }
    if (status == sz_success_k) {
        sz_size_t *keep_offsets = covering ? round->keep_offsets : (sz_size_t *)STRINGZILLA_NULL;
        arguments[0] = &round->chunk_offsets, arguments[1] = &round->chunk_slots, arguments[2] = &keep_offsets;
        arguments[3] = &round->exhausted, arguments[4] = &round->haystack_offsets, arguments[5] = &boundaries;
        status = sz_substrings_launch_cuda_(entry_points->haystack_offsets, sz_substrings_grid_cuda_(boundaries),
                                            arguments, 0, stream);
    }
    return status;
}

/** Whether every argument the device verbs read or write is one a kernel can address. */
STRINGZILLA_INLINE sz_bool_t sz_substrings_resident_cuda_(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks) {
    return (sz_bool_t)(sz_memory_accessible_cuda_(engine->memory_device, engine->memory_bytes) &&
                       sz_strings_accessible_cuda_(haystacks));
}

#pragma endregion Host Plumbing

#pragma region Construction

/** Compiles @p needles on the device the caller already made current, for the tier whose
 *  @p entry_points its rounds launch, which is every step of
 *  @ref sz_substrings_engine_init_scoped_cuda_ but the device scope; the host compiles the
 *  vocabulary into a host block and queues one copy of it into the stream's device memory. */
STRINGZILLA_INLINE sz_status_t sz_substrings_engine_init_cuda_(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_substrings_entry_points_cuda_t const *entry_points, sz_allocator_t *allocator,
    sz_stream_t stream) {
    sz_allocator_t host;
    sz_size_t staged_bytes;
    sz_status_t status;
    if (!sz_device_multiprocessors_cuda_()) return sz_missing_gpu_k;
    if (!allocator) {
        if ((status = sz_allocator_init_heap(&host)) != sz_success_k) return status;
        allocator = &host;
    }
    if (!matches_budget) matches_budget = (sz_size_t)sz_substrings_gpu_matches_budget_default_k;
    if (!haystacks_budget) haystacks_budget = (sz_size_t)sz_substrings_gpu_haystacks_budget_default_k;
    status = sz_substrings_engine_compile_(needles, case_sensitivity, overlap_policy, hot_states, matches_budget,
                                           entry_points->capability, allocator, stream, engine);
    if (status != sz_success_k) return status;
    staged_bytes = (sz_size_t)sz_substrings_walk_rows_cuda_(engine, entry_points) * engine->classes_count *
                   sizeof(sz_u32_t);
    engine->chunk_budget = sz_substrings_resident_threads_cuda_(
                               sz_substrings_walk_kernel_cuda_(engine, sz_false_k, entry_points), staged_bytes) *
                           sz_substrings_chunks_per_thread_simt_k;
    engine->haystacks_budget = haystacks_budget;
    status = sz_engine_mirror_cuda_(engine->memory, engine->memory_bytes, &engine->memory_device, stream);
    if (status != sz_success_k) sz_substrings_engine_free_(engine, stream);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_engine_init_scoped_cuda_(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_substrings_entry_points_cuda_t const *entry_points, sz_allocator_t *allocator,
    sz_stream_t stream) {
    int caller = 0;
    sz_substrings_engine_t built;
    memset(&built, 0, sizeof(built));
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_engine_init_cuda_(&built, needles, case_sensitivity, overlap_policy, hot_states,
                                             matches_budget, haystacks_budget, entry_points, allocator, stream);
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) *engine = built;
    return status;
}

#pragma endregion Construction

#pragma region Backends

/** Writes what a verb over no haystacks owes the caller: a zero @p overflow, and the one
 *  boundary of @p offsets when given. */
STRINGZILLA_INLINE sz_status_t sz_substrings_empty_cuda_(sz_size_t *offsets, sz_size_t *overflow, sz_stream_t stream) {
    sz_status_t const status = offsets ? sz_fill_cuda_(offsets, sizeof(sz_size_t), 0, stream) : sz_success_k;
    return status == sz_success_k ? sz_fill_cuda_(overflow, sizeof(sz_size_t), 0, stream) : status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_contains_cuda_(sz_substrings_engine_t const *engine,
                                                            sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                            void *workspace, sz_size_t workspace_bytes,
                                                            sz_substrings_entry_points_cuda_t const *entry_points,
                                                            sz_stream_t stream) {
    sz_substrings_round_cuda_t round;
    sz_size_t haystacks_count = haystacks->count;
    void *arguments[3];
    sz_status_t status;
    if (!haystacks->count) return sz_success_k;
    if (!sz_substrings_resident_cuda_(engine, haystacks)) return sz_device_memory_mismatch_k;
    if (!sz_memory_accessible_cuda_(contained, sz_size_divide_round_up(haystacks->count, 8)))
        return sz_device_memory_mismatch_k;
    status = sz_substrings_workspace_check_cuda_(engine, haystacks->count, workspace, workspace_bytes, entry_points);
    if (status != sz_success_k) return status;

    status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_first_cuda_k, STRINGZILLA_NULL,
                                      STRINGZILLA_NULL, workspace, &round, entry_points, stream);
    if (status != sz_success_k) return status;

    arguments[0] = &round.haystack_offsets, arguments[1] = &contained, arguments[2] = &haystacks_count;
    return sz_substrings_launch_cuda_(entry_points->contains, sz_substrings_grid_cuda_(haystacks_count), arguments, 0,
                                      stream);
}

STRINGZILLA_INLINE sz_status_t sz_substrings_counts_cuda_(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                          sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                          sz_size_t workspace_bytes,
                                                          sz_substrings_entry_points_cuda_t const *entry_points,
                                                          sz_stream_t stream) {
    sz_substrings_round_cuda_t round;
    sz_size_t haystacks_count = haystacks->count;
    void *arguments[4];
    sz_status_t status;
    sz_size_t counts_stride_entries;
    sz_status_t const strided = sz_substrings_stride_check_(counts_stride, sizeof(sz_size_t), &counts_stride_entries);
    if (strided != sz_success_k) return strided;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_cuda_(overflow, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (!haystacks->count) return sz_substrings_empty_cuda_(STRINGZILLA_NULL, overflow, stream);
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    if (!sz_substrings_resident_cuda_(engine, haystacks)) return sz_device_memory_mismatch_k;
    if (!sz_memory_accessible_cuda_(counts, counts_entries * sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    status = sz_substrings_workspace_check_cuda_(engine, haystacks->count, workspace, workspace_bytes, entry_points);
    if (status != sz_success_k) return status;

    status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_unneeded_cuda_k, STRINGZILLA_NULL,
                                      overflow, workspace, &round, entry_points, stream);
    if (status != sz_success_k) return status;

    arguments[0] = &round.haystack_offsets, arguments[1] = &counts, arguments[2] = &counts_stride_entries;
    arguments[3] = &haystacks_count;
    return sz_substrings_launch_cuda_(entry_points->counts, sz_substrings_grid_cuda_(haystacks_count), arguments, 0,
                                      stream);
}

STRINGZILLA_INLINE sz_status_t sz_substrings_find_cuda_(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_substrings_entry_points_cuda_t const *entry_points,
                                                        sz_stream_t stream) {
    sz_substrings_round_cuda_t round;
    sz_size_t haystacks_count = haystacks->count;
    void *arguments[6];
    sz_status_t status;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_cuda_(overflow, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (!sz_memory_accessible_cuda_(
            matches_offsets, sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))))
        return sz_device_memory_mismatch_k;
    if (!haystacks->count) return sz_substrings_empty_cuda_(matches_offsets, overflow, stream);
    if (!sz_substrings_resident_cuda_(engine, haystacks)) return sz_device_memory_mismatch_k;
    if (matches_capacity &&
        !sz_memory_accessible_cuda_(matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t))))
        return sz_device_memory_mismatch_k;
    status = sz_substrings_workspace_check_cuda_(engine, haystacks->count, workspace, workspace_bytes, entry_points);
    if (status != sz_success_k) return status;

    // The boundaries land straight in the caller's array, which is the same shape a rewrite already takes.
    status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_needed_cuda_k, matches_offsets, overflow,
                                      workspace, &round, entry_points, stream);
    if (status != sz_success_k) return status;

    // The survivor count lives on the device, so the clip at the capacity is a kernel rather than a copy.
    arguments[0] = &round.reported, arguments[1] = &round.exhausted, arguments[2] = &matches_offsets;
    arguments[3] = &haystacks_count, arguments[4] = &matches, arguments[5] = &matches_capacity;
    return sz_substrings_launch_cuda_(entry_points->store_matches, sz_substrings_grid_cuda_(matches_capacity),
                                      arguments, 0, stream);
}

STRINGZILLA_INLINE sz_status_t sz_substrings_replace_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_strings_view_t const *replacements,
    sz_ptr_t target, sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_substrings_round_cuda_t round;
    sz_strings_view_t launched_haystacks, launched_replacements;
    sz_size_t boundaries = haystacks->count + 1;
    void *arguments[9];
    sz_status_t status;
    // A substitution over matches that share bytes is not a function, so there is no cover to apply.
    if (engine->overlap_policy == sz_substrings_overlapping_k) return sz_status_unknown_k;
    if (replacements->count != engine->needles_count) return sz_unexpected_dimensions_k;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_cuda_(overflow, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (!sz_memory_accessible_cuda_(
            offsets, sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))))
        return sz_device_memory_mismatch_k;
    if (!haystacks->count) return sz_substrings_empty_cuda_(offsets, overflow, stream);
    if (!sz_substrings_resident_cuda_(engine, haystacks)) return sz_device_memory_mismatch_k;
    if (!sz_strings_accessible_cuda_(replacements)) return sz_device_memory_mismatch_k;
    if (target_capacity && !sz_memory_accessible_cuda_(target, target_capacity)) return sz_device_memory_mismatch_k;
    status = sz_substrings_workspace_check_cuda_(engine, haystacks->count, workspace, workspace_bytes, entry_points);
    if (status != sz_success_k) return status;

    status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_needed_cuda_k, STRINGZILLA_NULL,
                                      overflow, workspace, &round, entry_points, stream);
    if (status != sz_success_k) return status;
    launched_haystacks = *haystacks, launched_replacements = *replacements;

    // One block per haystack, so the drift scan a rewrite needs stays inside one block's carry.
    arguments[0] = &launched_haystacks, arguments[1] = &launched_replacements;
    arguments[2] = &round.haystack_offsets, arguments[3] = &round.reported, arguments[4] = &round.exhausted;
    arguments[5] = &round.gap_offsets, arguments[6] = &offsets;
    status = sz_substrings_launch_cuda_(
        entry_points->rewrite_offsets,
        sz_substrings_grid_cuda_(haystacks->count * sz_substrings_threads_per_block_simt_k), arguments, 0, stream);
    if (status == sz_success_k)
        status = sz_substrings_scan_cuda_(offsets, boundaries, STRINGZILLA_NULL, entry_points->scan,
                                          entry_points->cluster_blocks, &round, stream);
    // The copy's grid comes from the caller's own capacity, which is the last host number a rewrite needs.
    if (status == sz_success_k) {
        arguments[0] = &launched_haystacks, arguments[1] = &launched_replacements;
        arguments[2] = &round.haystack_offsets, arguments[3] = &round.reported, arguments[4] = &round.gap_offsets;
        arguments[5] = &offsets, arguments[6] = &round.exhausted, arguments[7] = &target;
        arguments[8] = &target_capacity;
        status = sz_substrings_launch_cuda_(entry_points->rewrite_copy, sz_substrings_grid_cuda_(target_capacity),
                                            arguments, 0, stream);
    }
    return status;
}

/**
 *  @brief Counts every needle of every haystack into the workspace's pairs table, walking the
 *      chunks a counting round walks, then adds each pair's term into its haystack's sum.
 *  @param[out] sums Each haystack's sum, in the round's chunk slots, which scoring leaves unused.
 *  @param[out] overflowed Each haystack's flag, set where the table missed one of its pairs, in the
 *      round's match boundaries, which scoring leaves unused as well.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_bm25_pairs_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, void *workspace, unsigned long long **sums,
    sz_size_t **overflowed, sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_substrings_arena_cuda_t const arena = sz_substrings_arena_cuda_(engine, haystacks->count, entry_points);
    void const *const walk = sz_substrings_pairs_kernel_cuda_(engine, entry_points);
    sz_u32_t staged_rows = sz_substrings_staged_rows_cuda_(engine, walk, 0, sz_substrings_stage_whole_cuda_k);
    sz_size_t const staged_bytes = (sz_size_t)staged_rows * engine->classes_count * sizeof(sz_u32_t);
    sz_size_t boundaries = haystacks->count + 1;
    sz_substrings_engine_t launched_engine = sz_substrings_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_substrings_bm25_t launched_parameters = *parameters;
    sz_substrings_round_cuda_t round;
    sz_substrings_pairs_simt_t pairs;
    void *arguments[6];
    sz_status_t status;
    sz_substrings_round_bind_cuda_(engine, workspace, haystacks->count, &round, entry_points);
    pairs.keys = (sz_u64_t *)sz_advance_bytes_(workspace, arena.pairs);
    pairs.counts = (sz_u32_t *)(pairs.keys + arena.pairs_capacity);
    pairs.capacity = arena.pairs_capacity, pairs.needles_count = engine->needles_count;
    pairs.overflowed = round.haystack_offsets;
    *sums = (unsigned long long *)round.chunk_slots, *overflowed = round.haystack_offsets;
    // Zeroes the flags and the sums with the rest of the round's head.
    status = sz_substrings_arena_clear_cuda_(engine, workspace, haystacks->count, entry_points, stream);
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = &round.chunk_offsets;
        status = sz_substrings_launch_cuda_(entry_points->chunk_counts, sz_substrings_grid_cuda_(haystacks->count),
                                            arguments, 0, stream);
    }
    if (status == sz_success_k)
        status = sz_substrings_scan_cuda_(round.chunk_offsets, boundaries, STRINGZILLA_NULL, entry_points->scan_bounded,
                                          entry_points->cluster_blocks, &round, stream);
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &staged_rows, arguments[2] = &launched_haystacks;
        arguments[3] = &round.chunk_offsets, arguments[4] = &pairs;
        status = sz_substrings_launch_cuda_(walk, sz_substrings_grid_for_cuda_(walk, staged_bytes, round.slots_count),
                                            arguments, staged_bytes, stream);
    }
    if (status == sz_success_k) {
        arguments[0] = &pairs, arguments[1] = &launched_haystacks, arguments[2] = &document_lengths;
        arguments[3] = &launched_parameters, arguments[4] = &needle_weights, arguments[5] = sums;
        status = sz_substrings_launch_cuda_(entry_points->bm25_pairs, sz_substrings_grid_cuda_(pairs.capacity),
                                            arguments, 0, stream);
    }
    return status;
}

/**
 *  @brief Scores every haystack through a round of the pairs table, the ones it missed with a
 *      block of their own, or, given @p clustered, each with a whole cluster of blocks where the
 *      batch holds too few haystacks to fill the device.
 *  @param[in] clustered The kernel walking one haystack per cluster, which Hopper's tier passes,
 *      or @c STRINGZILLA_NULL.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_bm25_scores_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, void const *clustered,
    sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    void const *kernel = entry_points->bm25;
    sz_substrings_arena_cuda_t const arena = sz_substrings_arena_cuda_(engine, haystacks->count, entry_points);
    sz_size_t const needles_count = engine->needles_count;
    sz_size_t const table_slots = sz_substrings_tally_slots_for_simt_(needles_count);
    sz_substrings_tally_layout_simt_t const layout = needles_count <= sz_substrings_tally_slots_simt_k
                                                         ? sz_substrings_tally_direct_simt_k
                                                         : sz_substrings_tally_hashed_simt_k;
    sz_size_t const table_bytes = (layout == sz_substrings_tally_hashed_simt_k ? 2 : 1) * table_slots *
                                  sizeof(sz_u32_t);
    sz_size_t const accepts_bytes = sz_substrings_accepts_words_cuda_(engine) * sizeof(sz_u32_t);
    sz_substrings_engine_t engine_copy;
    sz_strings_view_t haystacks_copy = *haystacks;
    sz_substrings_bm25_t parameters_copy;
    sz_u32_t *overflow_rows = STRINGZILLA_NULL;
    unsigned long long *sums = STRINGZILLA_NULL;
    sz_size_t *overflowed = STRINGZILLA_NULL;
    sz_size_t reserved_bytes = table_bytes, shared_bytes, blocks, resident, clusters, cluster_blocks = 1;
    sz_u32_t staged_accepts_words = 0, staged_count;
    dim3 grid, block;
    void *arguments[12];
    sz_status_t status = sz_substrings_bm25_check(parameters, needle_weights);
    if (status != sz_success_k) return status;
    sz_size_t scores_stride_entries;
    sz_status_t const strided = sz_substrings_stride_check_(scores_stride, sizeof(sz_f32_t), &scores_stride_entries);
    if (strided != sz_success_k) return strided;
    if (!haystacks->count) return sz_success_k;
    sz_size_t const scores_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, scores_stride_entries), 1);
    if (scores_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_f32_t)) return sz_unexpected_dimensions_k;
    if (!sz_substrings_resident_cuda_(engine, haystacks)) return sz_device_memory_mismatch_k;
    if (!sz_memory_accessible_cuda_(scores, scores_entries * sizeof(sz_f32_t))) return sz_device_memory_mismatch_k;
    if (needles_count && !sz_memory_accessible_cuda_(needle_weights, needles_count * sizeof(sz_f32_t)))
        return sz_device_memory_mismatch_k;
    if (document_lengths &&
        !sz_memory_accessible_cuda_(document_lengths, sz_size_saturating_mul(haystacks->count, sizeof(sz_f32_t))))
        return sz_device_memory_mismatch_k;
    status = sz_substrings_workspace_check_cuda_(engine, haystacks->count, workspace, workspace_bytes, entry_points);
    if (status != sz_success_k) return status;
    engine_copy = sz_substrings_engine_on_device_(engine);

    // The acceptance bitmap is read on every step, so it is staged whenever it fits without costing a block.
    if (table_bytes + accepts_bytes <= sz_device_shared_bytes_per_block_cuda_() &&
        sz_substrings_resident_blocks_cuda_(kernel, table_bytes + accepts_bytes) >=
            sz_substrings_resident_blocks_cuda_(kernel, table_bytes))
        staged_accepts_words = (sz_u32_t)(accepts_bytes / sizeof(sz_u32_t)), reserved_bytes += accepts_bytes;
    staged_count = sz_substrings_staged_rows_cuda_(engine, kernel, reserved_bytes, sz_substrings_stage_prefix_cuda_k);
    shared_bytes = reserved_bytes + (sz_size_t)staged_count * engine->classes_count * sizeof(sz_u32_t);
    resident = sz_substrings_multiprocessors_cuda_() * sz_substrings_resident_blocks_cuda_(kernel, shared_bytes);
    blocks = sz_min_of_two(haystacks->count, resident);
    // Fewer haystacks than resident blocks would leave each one the table missed to a lone block,
    // so where the tier groups blocks, each takes a whole cluster instead.
    clusters = clustered && haystacks->count < resident
                   ? sz_resident_clusters_cuda_(clustered, sz_substrings_threads_per_block_simt_k, shared_bytes,
                                                sz_cluster_blocks_cuda_k)
                   : 0;
    if (layout == sz_substrings_tally_hashed_simt_k)
        clusters = sz_min_of_two(clusters, arena.overflow_count / sz_cluster_blocks_cuda_k);
    if (clusters) {
        kernel = clustered, cluster_blocks = sz_cluster_blocks_cuda_k;
        blocks = sz_min_of_two(haystacks->count, clusters) * cluster_blocks;
    }

    // A hashed tally spills into one workspace row per block, so the block count is capped by the
    // rows the workspace was sized for rather than by what the device has free at this moment.
    if (layout == sz_substrings_tally_hashed_simt_k) {
        if (cluster_blocks == 1) blocks = sz_max_of_two(sz_min_of_two(blocks, arena.overflow_count), (sz_size_t)1);
        overflow_rows = (sz_u32_t *)sz_advance_bytes_(workspace, arena.overflow_rows);
    }
    // Whatever the workspace held, the pairs table and the spill rows are read before written.
    status = sz_fill_cuda_((sz_ptr_t)workspace + arena.pairs, arena.total - arena.pairs, 0, stream);
    if (status != sz_success_k) return status;
    status = sz_substrings_bm25_pairs_cuda_(engine, haystacks, document_lengths, parameters, needle_weights, workspace,
                                            &sums, &overflowed, entry_points, stream);
    if (status != sz_success_k) return status;

    parameters_copy = *parameters;
    arguments[0] = &engine_copy, arguments[1] = &haystacks_copy, arguments[2] = &document_lengths;
    arguments[3] = &parameters_copy, arguments[4] = &needle_weights, arguments[5] = &overflow_rows;
    arguments[6] = &scores, arguments[7] = &scores_stride_entries, arguments[8] = &staged_accepts_words;
    arguments[9] = &staged_count, arguments[10] = &sums, arguments[11] = &overflowed;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = sz_substrings_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_clustered_cuda_(kernel, grid, block, arguments, shared_bytes, cluster_blocks, stream);
}

/*  Each launcher makes the engine's device current around its helper, and restores the caller's. */

STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_size_t haystacks_count, sz_workspace_t *workspace,
    sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_size_t bytes;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_memory_accessible_cuda_(engine->memory_device, engine->memory_bytes)
                 ? sz_substrings_workspace_cuda_(engine, haystacks_count, &bytes, entry_points)
                 : sz_device_memory_mismatch_k;
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_contains_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_u1x8_t *contained, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_contains_cuda_(engine, haystacks, contained, workspace, workspace_bytes, entry_points,
                                          stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_counts_scoped_cuda_(sz_substrings_engine_t const *engine,
                                                                 sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                                 sz_size_t counts_stride, sz_size_t *overflow,
                                                                 void *workspace, sz_size_t workspace_bytes,
                                                                 sz_substrings_entry_points_cuda_t const *entry_points,
                                                                 sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_counts_cuda_(engine, haystacks, counts, counts_stride, overflow, workspace, workspace_bytes,
                                        entry_points, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_find_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_match_t *matches,
    sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_find_cuda_(engine, haystacks, matches, matches_capacity, matches_offsets, overflow,
                                      workspace, workspace_bytes, entry_points, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_replace_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_strings_view_t const *replacements,
    sz_ptr_t target, sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_replace_cuda_(engine, haystacks, replacements, target, target_capacity, offsets, overflow,
                                         workspace, workspace_bytes, entry_points, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_bm25_scores_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, void const *clustered,
    sz_substrings_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_bm25_scores_cuda_(engine, haystacks, document_lengths, parameters, needle_weights, scores,
                                             scores_stride, workspace, workspace_bytes, clustered, entry_points,
                                             stream);
    sz_device_leave_cuda_(caller);
    return status;
}

#pragma endregion Backends

#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_SUBSTRINGS

/** Scans values in place, as @ref sz_substrings_scan_tile_simt_ does, over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_scan_cuda_kernel_(sz_size_t *values, sz_size_t count, sz_size_t const *live,
                                    sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states, sz_u64_t *stale) {
    sz_substrings_scan_tile_simt_(values, count, live, elements_per_tile, chain, states, stale, sz_block_scan_cuda_,
                                  sz_block_sum_cuda_, sz_chain_tile_simt_, sz_chain_look_back_cuda_);
}

/** Scans chunk counts and keep flags in place, as @ref sz_substrings_scan_tile_simt_ does, over
 *  CUDA's warps in 32 bits, which a round's chunks bound. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_scan_bounded_cuda_kernel_(sz_size_t *values, sz_size_t count, sz_size_t const *live,
                                            sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states,
                                            sz_u64_t *stale) {
    sz_substrings_scan_tile_simt_(values, count, live, elements_per_tile, chain, states, stale,
                                  sz_block_scan_bounded_cuda_, sz_block_sum_cuda_, sz_chain_tile_simt_,
                                  sz_chain_look_back_cuda_);
}

/** @ref sz_substrings_scan_sized_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_scan_sized_cuda_kernel_(sz_size_t *chunk_slots, sz_size_t count, sz_size_t const *chunks_count,
                                          sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states,
                                          sz_u64_t *stale, sz_size_t matches_budget, sz_bool_t emitting,
                                          sz_size_t *found, sz_size_t *exhausted, sz_size_t *overflow) {
    sz_substrings_scan_sized_simt_(chunk_slots, count, chunks_count, elements_per_tile, chain, states, stale,
                                   matches_budget, emitting, found, exhausted, overflow, sz_block_scan_cuda_,
                                   sz_block_sum_cuda_, sz_chain_tile_simt_, sz_chain_look_back_cuda_);
}

/** @ref sz_substrings_chunk_counts_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_chunk_counts_cuda_kernel_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                            sz_size_t *chunk_offsets) {
    sz_substrings_chunk_counts_simt_(engine, haystacks, chunk_offsets);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_walk_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                          sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                          sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_walk_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                            sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                            sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_mark_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                          sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                          sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_marking_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_mark_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                            sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                            sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_marking_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_keep_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                          sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                          sz_size_t *chunk_slots, sz_size_t slots_count, sz_u32_t *kept,
                                          sz_substrings_spill_simt_t *spills, sz_size_t *spilled,
                                          sz_size_t spills_capacity) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, slots_count, kept, spills, spilled, spills_capacity,
                                    STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_keep_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                            sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                            sz_size_t *chunk_slots, sz_size_t slots_count, sz_u32_t *kept,
                                            sz_substrings_spill_simt_t *spills, sz_size_t *spilled,
                                            sz_size_t spills_capacity) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, slots_count, kept, spills, spilled, spills_capacity,
                                    STRINGZILLA_NULL, STRINGZILLA_NULL);
}

/** @ref sz_substrings_gather_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_gather_cuda_kernel_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                      sz_size_t const *chunk_offsets, sz_size_t const *exhausted,
                                      sz_size_t const *chunk_slots, sz_size_t slots_count, sz_u32_t const *kept,
                                      sz_substrings_spill_simt_t const *spills, sz_size_t const *spilled,
                                      sz_match_t *matches) {
    sz_substrings_gather_simt_(engine, haystacks, chunk_offsets, exhausted, chunk_slots, slots_count, kept, spills,
                               spilled, matches);
}

/** @ref sz_substrings_bm25_pairs_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_bm25_pairs_cuda_kernel_(sz_substrings_pairs_simt_t pairs, sz_strings_view_t haystacks,
                                          sz_f32_t const *document_lengths, sz_substrings_bm25_t parameters,
                                          sz_f32_t const *needle_weights, unsigned long long *sums) {
    sz_substrings_bm25_pairs_simt_(pairs, haystacks, document_lengths, parameters, needle_weights, sums);
}

/** @ref sz_substrings_link_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_link_cuda_kernel_(sz_match_t const *matches, sz_size_t const *found, sz_size_t const *exhausted,
                                    sz_size_t longest, sz_substrings_overlap_policy_t policy, sz_size_t *jumps,
                                    sz_size_t *keep) {
    sz_substrings_link_simt_(matches, found, exhausted, longest, policy, jumps, keep);
}

/** @ref sz_substrings_double_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_double_cuda_kernel_(sz_size_t const *found, sz_size_t const *exhausted, sz_size_t const *jumps,
                                      sz_size_t *doubled, sz_size_t *keep) {
    sz_substrings_double_simt_(found, exhausted, jumps, doubled, keep);
}

/** @ref sz_substrings_compact_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_compact_cuda_kernel_(sz_match_t const *matches, sz_size_t const *found, sz_size_t const *exhausted,
                                       sz_size_t const *keep_offsets, sz_match_t *survivors) {
    sz_substrings_compact_simt_(matches, found, exhausted, keep_offsets, survivors);
}

/** @ref sz_substrings_haystack_offsets_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_haystack_offsets_cuda_kernel_(sz_size_t const *chunk_offsets, sz_size_t const *chunk_slots,
                                                sz_size_t const *keep_offsets, sz_size_t const *exhausted,
                                                sz_size_t *haystack_offsets, sz_size_t count) {
    sz_substrings_haystack_offsets_simt_(chunk_offsets, chunk_slots, keep_offsets, exhausted, haystack_offsets, count);
}

/** @ref sz_substrings_counts_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_counts_cuda_kernel_(sz_size_t const *haystack_offsets, sz_size_t *counts, sz_size_t counts_stride,
                                      sz_size_t count) {
    sz_substrings_counts_simt_(haystack_offsets, counts, counts_stride, count);
}

/** @ref sz_substrings_store_matches_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_store_matches_cuda_kernel_(sz_match_t const *reported, sz_size_t const *exhausted,
                                             sz_size_t const *matches_offsets, sz_size_t haystacks_count,
                                             sz_match_t *matches, sz_size_t matches_capacity) {
    sz_substrings_store_matches_simt_(reported, exhausted, matches_offsets, haystacks_count, matches, matches_capacity);
}

/** @ref sz_substrings_rewrite_copy_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_rewrite_copy_cuda_kernel_(sz_strings_view_t haystacks, sz_strings_view_t replacements,
                                            sz_size_t const *haystack_offsets, sz_match_t const *matches,
                                            sz_size_t const *gap_offsets, sz_size_t const *output_offsets,
                                            sz_size_t const *exhausted, sz_ptr_t output, sz_size_t output_capacity) {
    sz_substrings_rewrite_copy_simt_(haystacks, replacements, haystack_offsets, matches, gap_offsets, output_offsets,
                                     exhausted, output, output_capacity);
}

/** One lane per haystack marks whether its boundaries enclose a match, with CUDA's ballot. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_contains_cuda_kernel_(sz_size_t const *haystack_offsets, sz_u1x8_t *contained, sz_size_t count) {
    sz_substrings_contains_simt_(haystack_offsets, contained, count, sz_lanes_ballot_cuda_);
}

/** @ref sz_substrings_bm25_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_bm25_cuda_kernel_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                    sz_f32_t const *document_lengths, sz_substrings_bm25_t parameters,
                                    sz_f32_t const *needle_weights, sz_u32_t *overflow_rows, sz_f32_t *scores,
                                    sz_size_t scores_stride, sz_u32_t staged_accepts_words, sz_u32_t staged_count,
                                    unsigned long long const *sums, sz_size_t const *overflowed) {
    sz_substrings_bm25_simt_(engine, haystacks, document_lengths, parameters, needle_weights, overflow_rows, scores,
                             scores_stride, staged_accepts_words, staged_count, sums, overflowed,
                             sz_u64_lanes_sum_cuda_);
}

/** The cased pairs walk, counting each pair once per counter among the warp's lanes. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_pairs_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                           sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                           sz_substrings_pairs_simt_t pairs) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_tallying_k, staged_count, haystacks,
                                    chunk_offsets, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    STRINGZILLA_NULL, 0, &pairs, sz_u32_increment_cuda_);
}

/** The uncased pairs walk, counting each pair once per counter among the warp's lanes. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_pairs_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                             sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                             sz_substrings_pairs_simt_t pairs) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_tallying_k, staged_count, haystacks,
                                    chunk_offsets, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    STRINGZILLA_NULL, 0, &pairs, sz_u32_increment_cuda_);
}

/** @ref sz_substrings_rewrite_offsets_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_rewrite_offsets_cuda_kernel_(sz_strings_view_t haystacks, sz_strings_view_t replacements,
                                               sz_size_t const *haystack_offsets, sz_match_t const *matches,
                                               sz_size_t const *exhausted, sz_size_t *gap_offsets,
                                               sz_size_t *output_sizes) {
    sz_substrings_rewrite_offsets_simt_(haystacks, replacements, haystack_offsets, matches, exhausted, gap_offsets,
                                        output_sizes, sz_block_scan_cuda_);
}

/** The CUDA tier's entry points, scanning through @c shfl.sync . */
static sz_substrings_entry_points_cuda_t const sz_substrings_entry_points_cuda_ = {
    (void const *)sz_substrings_scan_cuda_kernel_,
    (void const *)sz_substrings_scan_bounded_cuda_kernel_,
    (void const *)sz_substrings_scan_sized_cuda_kernel_,
    (void const *)sz_substrings_rewrite_offsets_cuda_kernel_,
    (void const *)sz_substrings_chunk_counts_cuda_kernel_,
    (void const *)sz_substrings_walk_cased_cuda_kernel_,
    (void const *)sz_substrings_walk_uncased_cuda_kernel_,
    (void const *)sz_substrings_mark_cased_cuda_kernel_,
    (void const *)sz_substrings_mark_uncased_cuda_kernel_,
    (void const *)sz_substrings_keep_cased_cuda_kernel_,
    (void const *)sz_substrings_keep_uncased_cuda_kernel_,
    (void const *)sz_substrings_gather_cuda_kernel_,
    (void const *)sz_substrings_link_cuda_kernel_,
    (void const *)sz_substrings_double_cuda_kernel_,
    (void const *)sz_substrings_compact_cuda_kernel_,
    (void const *)sz_substrings_haystack_offsets_cuda_kernel_,
    (void const *)sz_substrings_counts_cuda_kernel_,
    (void const *)sz_substrings_store_matches_cuda_kernel_,
    (void const *)sz_substrings_rewrite_copy_cuda_kernel_,
    (void const *)sz_substrings_contains_cuda_kernel_,
    (void const *)sz_substrings_pairs_cased_cuda_kernel_,
    (void const *)sz_substrings_pairs_uncased_cuda_kernel_,
    (void const *)sz_substrings_bm25_pairs_cuda_kernel_,
    (void const *)sz_substrings_bm25_cuda_kernel_,
    1,
    sz_cap_cuda_k,
};

STRINGZILLA_API sz_status_t sz_substrings_engine_init_cuda(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream) {
    return sz_substrings_engine_init_scoped_cuda_(engine, needles, case_sensitivity, overlap_policy, hot_states,
                                                  matches_budget, haystacks_budget, &sz_substrings_entry_points_cuda_,
                                                  allocator, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_workspace_cuda(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    sz_unused_(haystacks_bytes);
    return sz_substrings_workspace_scoped_cuda_(engine, haystacks_count, workspace, &sz_substrings_entry_points_cuda_,
                                                stream);
}

STRINGZILLA_API sz_status_t sz_substrings_contains_cuda(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_contains_scoped_cuda_(engine, haystacks, contained, workspace, workspace_bytes,
                                               &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_counts_cuda(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_counts_scoped_cuda_(engine, haystacks, counts, counts_stride, overflow, workspace,
                                             workspace_bytes, &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_find_cuda(sz_substrings_engine_t const *engine,
                                                    sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                    sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                    sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_find_scoped_cuda_(engine, haystacks, matches, matches_capacity, matches_offsets, overflow,
                                           workspace, workspace_bytes, &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_replace_cuda(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_replace_scoped_cuda_(engine, haystacks, replacements, target, target_capacity, offsets,
                                              overflow, workspace, workspace_bytes, &sz_substrings_entry_points_cuda_,
                                              stream);
}

STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_cuda(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_bm25_scores_scoped_cuda_(engine, haystacks, document_lengths, parameters, needle_weights,
                                                  scores, scores_stride, workspace, workspace_bytes, STRINGZILLA_NULL,
                                                  &sz_substrings_entry_points_cuda_, stream);
}
#endif // STRINGZILLA_FAMILY_SUBSTRINGS

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_SUBSTRINGS_CUDA_CUH_
