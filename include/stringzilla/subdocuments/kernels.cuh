/**
 *  @file include/stringzilla/subdocuments/kernels.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief StringZilla's own launch bodies over the walks of <tt>subdocuments/simt.cuh</tt>, and the
 *      host side of their launches, which products never include, as only the <tt>cuda.cuh</tt> and
 *      <tt>rocm.cuh</tt> beside this file launch them, handing over their own runtime steps.
 *
 *  Every verb only enqueues, out of the caller's workspace, which the host splits by the plan the
 *  workspace holds, never by anything the documents hold. A routing launch settles which documents
 *  of the batch are large; the first launch counts, listing the documents needing more frames than
 *  its stacks hold, and a second launch walks the listed ones on as many stacks as fit. The large
 *  documents the counting walks list then walk over chunks in one pipeline past both launches'
 *  stacks, every launch spanning the most the workspace holds and reading from the header how much
 *  the call has. A search stages each walker's matches while counting, so its first storing launch
 *  moves them, scans the counts, and reruns only the walks it must. The last launch writes the
 *  first malformed document and the overflow into the caller's words.
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_KERNELS_CUH_
#define STRINGZILLA_SUBDOCUMENTS_KERNELS_CUH_

#include "stringzilla/subdocuments/simt.cuh" // `sz_subdocuments_large_simt_t`

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

#ifdef __cplusplus
extern "C" {
#endif

/*  StringZilla's own kernels and the bodies they share, which read @c blockIdx, declare
 *  @c __shared__, publish through atomics and drive the multi-launch rounds each vendor's host side
 *  sizes; the walks of <tt>subdocuments/simt.cuh</tt> do the walking. */
#pragma region Kernels

/** Empties the count of @p document of @p length bytes and lists it for the cooperative walk when
 *  it is past @p large_bytes or needs more than @c sz_subdocuments_deep_frames_simt_k of its
 *  @p frames, and the listed chunks stay within the round's @c large_chunks; otherwise for the
 *  second launch, measuring its frames when @p frames is zero. */
STRINGZILLA_DEVICE void sz_subdocuments_list_simt_(sz_subdocuments_engine_t const *engine,
                                                   sz_subdocuments_round_simt_t const *round, sz_u8_t const *text,
                                                   sz_size_t document, sz_size_t length, sz_size_t frames,
                                                   sz_size_t large_bytes) {
    unsigned long long const chunks = sz_size_divide_round_up(length, sz_subdocuments_chunk_bytes_simt_k);
    unsigned long long *const listed_chunks = (unsigned long long *)&round->header->large_chunks;
    // A listed document no later walk seats keeps this count, never what an earlier call left.
    if (round->counted) round->counted[document] = 0;
    else round->counts[document * round->counts_stride] = 0;
    if (round->large_bytes != STRINGZILLA_SIZE_MAX && length <= 0xFFFFFFFFull &&
        (length > large_bytes || frames > sz_subdocuments_deep_frames_simt_k)) {
        if (atomicAdd(listed_chunks, chunks) + chunks <= round->large_chunks) {
            sz_size_t const slot = (sz_size_t)atomicAdd((unsigned long long *)&round->header->large_count, 1ull);
            round->large[2 * slot] = document, round->large[2 * slot + 1] = length;
            return;
        }
        atomicAdd(listed_chunks, 0ull - chunks);
    }
    if (!frames) frames = sz_subdocuments_frames_simt_(engine, text, length);
    round->deep[atomicAdd((unsigned long long *)&round->header->deep_count, 1ull)] = document;
    atomicMax((unsigned long long *)&round->header->frames, (unsigned long long)frames);
}

/**
 *  @brief Walks every document, or every listed one, as walker @p walker of a launch's walkers,
 *      each a thread or a group of lanes: counting, or storing where the counts scanned to.
 *
 *  JSON documents walk on the lanes of @p group, its vendor's lane steps, and XML ones on a thread,
 *  with @p group null.
 *
 *  A counting walk writes each count, and lists a document needing more frames than the walker's
 *  stack holds for the second launch, measuring how many; only lane zero of the @p lanes walking
 *  one document lists or refuses it, and every lane writes the same values. A storing walk writes
 *  each document's boundary and, when any of its matches fits, the matches; one cut short by its
 *  stack is stored again by the second launch. With @c staging_capacity set, the first launch's
 *  counting walk also writes each document's matches into the walker's own staging slots while they
 *  fit, marking where in @c staged, and its storing walk moves those instead of walking. A document
 *  past the header's @c large_bytes, or under the same paths one needing a stack past
 *  @c sz_subdocuments_deep_frames_simt_k frames, is left to the cooperative walk: counting lists it
 *  and empties its count, and storing, which runs out of frames early, leaves its matches to be
 *  written over. A large one the cooperative walk has no room for goes to the second launch, which
 *  alone stores it.
 *
 *  The second launch reads from the header how many documents the first listed and how many frames
 *  the deepest needs, and seats as many walkers as the round's stacks hold, at most its @c threads;
 *  with none seated, its leader counts every listed document as overflow.
 */
STRINGZILLA_DEVICE void sz_subdocuments_walk_documents_simt_(sz_subdocuments_engine_t const *engine,
                                                             sz_strings_view_t const *documents,
                                                             sz_subdocuments_round_simt_t const *round,
                                                             sz_size_t walker, sz_size_t lane, sz_size_t lanes,
                                                             sz_simt_group_t const *group) {
    sz_size_t const items = round->listed ? (sz_size_t)round->header->deep_count : round->items;
    sz_size_t const frames = round->listed ? (sz_size_t)round->header->frames : round->frames;
    sz_size_t const frame_bytes = frames * round->frame_words * sizeof(sz_u64_t);
    sz_size_t const threads = round->listed && frame_bytes
                                  ? sz_min_of_two(round->threads, round->stacks_bytes / frame_bytes)
                                  : round->threads;
    sz_u64_t *const stack = round->stacks + walker * frames * round->frame_words;
    sz_u8_t *const key = (sz_u8_t *)round->keys + walker * round->key_bytes;
    sz_size_t const large_bytes = (sz_size_t)round->header->large_bytes;
    sz_bool_t const leader = (sz_bool_t)(lane == 0), staging = (sz_bool_t)(round->staging_capacity && !round->listed);
    sz_u32_t staged = 0;
    if (!threads && items && walker == 0 && leader && !round->storing)
        atomicAdd((unsigned long long *)&round->header->overflow, (unsigned long long)items);
    // Only the walkers the stacks were sized for walk, whatever the grid rounds up to.
    for (sz_size_t item = walker; walker < threads && item < items; item += threads) {
        sz_size_t const document = round->listed ? (sz_size_t)round->deep[item] : item;
        sz_u8_t const *const text = (sz_u8_t const *)sz_strings_start_simt_(*documents, document);
        sz_size_t const length = sz_strings_length_simt_(*documents, document);
        sz_match_t *const matches = round->storing ? round->matches
                                    : staging      ? round->staging + walker * round->staging_capacity + staged
                                                   : (sz_match_t *)STRINGZILLA_NULL;
        // A document cut short stores no match past its own end, where another document's start.
        sz_size_t const matches_capacity = round->storing
                                               ? sz_min_of_two(round->matches_capacity, round->counted[document + 1])
                                           : staging ? round->staging_capacity - staged
                                                     : 0;
        sz_size_t emitted = round->storing ? round->counted[document] : 0;
        sz_bool_t const large = (sz_bool_t)(!round->listed && length > large_bytes && length <= 0xFFFFFFFFull);
        sz_status_t status;
        if (round->storing) {
            round->matches_offsets[document] = emitted;
            if (document + 1 == documents->count)
                round->matches_offsets[documents->count] = round->counted[documents->count];
            if (emitted >= round->matches_capacity || large) continue;
            if (staging && round->staged[document] != STRINGZILLA_SIZE_MAX) {
                sz_match_t const *const source = round->staging + round->staged[document];
                sz_size_t const kept = sz_min_of_two(round->counted[document + 1], round->matches_capacity) - emitted;
                for (sz_size_t index = lane; index < kept; index += lanes)
                    round->matches[emitted + index] = source[index];
                continue;
            }
        }
        else if (large) {
            if (staging) round->staged[document] = STRINGZILLA_SIZE_MAX;
            if (leader) sz_subdocuments_list_simt_(engine, round, text, document, length, 0, large_bytes);
            continue;
        }
        status = !group ? sz_subdocuments_walk_markup_simt_(engine, text, length, document, stack, frames,
                                                            round->frame_words, round->key_bytes, matches,
                                                            matches_capacity, &emitted)
                        : sz_subdocuments_walk_simt_(engine, text, length, document, stack, frames, round->frame_words,
                                                     key, round->key_bytes, matches, matches_capacity, &emitted, group);
        if (round->storing) continue;
        if (staging) {
            sz_bool_t const kept = (sz_bool_t)(status == sz_success_k && emitted <= round->staging_capacity - staged);
            round->staged[document] = kept ? walker * round->staging_capacity + staged : STRINGZILLA_SIZE_MAX;
            staged += kept ? (sz_u32_t)emitted : 0u;
        }
        if (status == sz_success_k) {
            if (round->counted) round->counted[document] = emitted;
            else round->counts[document * round->counts_stride] = emitted;
        }
        else if (!leader) continue;
        else if (status == sz_invalid_syntax_k)
            atomicMin((unsigned long long *)&round->header->first_malformed, (unsigned long long)document);
        else if (!round->listed)
            sz_subdocuments_list_simt_(engine, round, text, document, length,
                                       sz_subdocuments_frames_simt_(engine, text, length), large_bytes);
    }
}

/** Writes the call's verdicts into the caller's words: the first malformed document, or
 *  @p count when none is, and the listed documents no stack fitted. */
STRINGZILLA_DEVICE void sz_subdocuments_publish_simt_(sz_subdocuments_header_simt_t const *header, sz_size_t count,
                                                      sz_size_t *malformed_index, sz_size_t *overflow) {
    if (blockIdx.x || threadIdx.x) return;
    *malformed_index = sz_min_of_two((sz_size_t)header->first_malformed, count);
    *overflow = (sz_size_t)header->overflow;
}

/** Reads into @p large what the launches before it published: the listed documents and their
 *  chunks, the first malformed document, the containers the scan of opening brackets numbered once
 *  it has run, and the rounds of pointer jumping the deepest nesting needs, whose parity names the
 *  buffer they leave the carried sets in. */
STRINGZILLA_DEVICE void sz_subdocuments_large_settle_simt_(sz_subdocuments_large_simt_t *large) {
    sz_subdocuments_header_simt_t const *const header = large->header;
    sz_size_t rounds = 0;
    large->listed = (sz_size_t)header->large_count, large->chunks = (sz_size_t)header->large_chunks;
    large->bound = (sz_size_t)header->first_malformed, large->containers = (sz_size_t)large->opens[large->chunks];
    while (((sz_u64_t)1 << rounds) < header->deepest) ++rounds;
    large->rounds = rounds, large->carried_buffer = (sz_u32_t)(rounds & 1);
}

/** Marks which documents a counting walk found a match in, a lane each, every group of 32 lanes
 *  storing what @p ballot gathers as four bytes of @p contained. */
STRINGZILLA_DEVICE void sz_subdocuments_contains_simt_(sz_size_t const *counted, sz_u1x8_t *contained, sz_size_t count,
                                                       sz_u32_t (*ballot)(int)) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x, lanes = sz_size_divide_round_up(count, 32) * 32;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; index < lanes; index += stride) {
        sz_u32_t const bits = ballot(index < count && counted[index] != 0);
        if (index % 32 == 0) sz_u1x8_store_simt_(contained, count, index, bits);
    }
}

/** Scans the tile @p ticket hands the block in place with @p block_scan, seeded by the totals the
 *  tiles before it publish in the cleared @p states for @p look_back to read, so the whole scan is
 *  one launch, as @c sz_regex_scan_tile_simt_ does; its own total takes one @p block_sum . */
STRINGZILLA_DEVICE void sz_subdocuments_scan_tile_simt_(
    sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states,
    sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *, unsigned),
    sz_size_t (*block_sum)(sz_size_t, sz_size_t *, unsigned), sz_size_t (*ticket)(sz_size_t *, sz_size_t),
    sz_size_t (*look_back)(sz_u64_t *, sz_size_t, sz_size_t)) {
    __shared__ sz_size_t shared[sz_subdocuments_threads_per_block_simt_k];
    sz_size_t const tiles = sz_size_divide_round_up(count, elements_per_tile);
    sz_size_t tile, begin, end, running = 0, first;
    tile = ticket(chain, tiles);
    if (tile == STRINGZILLA_SIZE_MAX) return;
    begin = tile * elements_per_tile;
    end = sz_min_of_two(begin + elements_per_tile, count);
    for (first = begin + threadIdx.x; first < end; first += blockDim.x) running += values[first];
    running = block_sum(running, shared, sz_subdocuments_threads_per_block_simt_k);
    // The look-back ends in the barrier that frees `shared` for the scans after it.
    running = look_back(states, tile, running);
    for (first = begin; first < end; first += blockDim.x) {
        sz_size_t const index = first + threadIdx.x;
        sz_size_t const value = index < end ? values[index] : 0;
        sz_size_t total = 0;
        sz_size_t const exclusive = block_scan(value, shared, &total, sz_subdocuments_threads_per_block_simt_k);
        if (index < end) values[index] = running + exclusive;
        running += total;
    }
}

/** Reduces each block's own tile of @c scanned into @c tiles with @p block_scan, the first of a
 *  scan's three launches. */
STRINGZILLA_DEVICE void sz_subdocuments_large_reduce_simt_(sz_subdocuments_large_simt_t const *large,
                                                           sz_u64_t (*block_scan)(sz_u64_t, sz_u64_t *, sz_u32_t,
                                                                                  sz_u64_t *, unsigned)) {
    __shared__ sz_u64_t shared[sz_subdocuments_threads_per_block_simt_k];
    sz_size_t const count = large->scanned_count, per_tile = sz_size_divide_round_up(count, large->scan_tiles);
    sz_size_t const begin = sz_min_of_two((sz_size_t)blockIdx.x * per_tile, count);
    sz_size_t const end = sz_min_of_two(begin + per_tile, count);
    sz_u64_t running = 0, total;
    for (sz_size_t first = begin; first < end; first += blockDim.x) {
        sz_size_t const index = first + threadIdx.x;
        block_scan(index < end ? large->scanned[index] : 0, shared, large->compose, &total,
                   sz_subdocuments_threads_per_block_simt_k);
        running = sz_subdocuments_combine_simt_(running, total, large->compose);
    }
    if (threadIdx.x == 0) large->tiles[blockIdx.x] = running;
}

/** Scans @c tiles in place on one block with @p block_scan, the second of a scan's three
 *  launches. */
STRINGZILLA_DEVICE void sz_subdocuments_large_carry_simt_(sz_subdocuments_large_simt_t const *large,
                                                          sz_u64_t (*block_scan)(sz_u64_t, sz_u64_t *, sz_u32_t,
                                                                                 sz_u64_t *, unsigned)) {
    __shared__ sz_u64_t shared[sz_subdocuments_threads_per_block_simt_k];
    sz_u64_t running = 0, total;
    for (sz_size_t first = 0; first < large->scan_tiles; first += blockDim.x) {
        sz_size_t const index = first + threadIdx.x;
        sz_u64_t const exclusive = block_scan(index < large->scan_tiles ? large->tiles[index] : 0, shared,
                                              large->compose, &total, sz_subdocuments_threads_per_block_simt_k);
        if (index < large->scan_tiles)
            large->tiles[index] = sz_subdocuments_combine_simt_(running, exclusive, large->compose);
        running = sz_subdocuments_combine_simt_(running, total, large->compose);
    }
}

/** Scans each block's own tile of @c scanned in place from the carry before it with
 *  @p block_scan, the last of three launches. */
STRINGZILLA_DEVICE void sz_subdocuments_large_apply_simt_(sz_subdocuments_large_simt_t const *large,
                                                          sz_u64_t (*block_scan)(sz_u64_t, sz_u64_t *, sz_u32_t,
                                                                                 sz_u64_t *, unsigned)) {
    __shared__ sz_u64_t shared[sz_subdocuments_threads_per_block_simt_k];
    sz_size_t const count = large->scanned_count, per_tile = sz_size_divide_round_up(count, large->scan_tiles);
    sz_size_t const begin = sz_min_of_two((sz_size_t)blockIdx.x * per_tile, count);
    sz_size_t const end = sz_min_of_two(begin + per_tile, count);
    sz_u64_t running = large->tiles[blockIdx.x], total;
    for (sz_size_t first = begin; first < end; first += blockDim.x) {
        sz_size_t const index = first + threadIdx.x;
        sz_u64_t const exclusive = block_scan(index < end ? large->scanned[index] : 0, shared, large->compose, &total,
                                              sz_subdocuments_threads_per_block_simt_k);
        if (index < end) large->scanned[index] = sz_subdocuments_combine_simt_(running, exclusive, large->compose);
        running = sz_subdocuments_combine_simt_(running, total, large->compose);
    }
}

/** Drops @p chunk where its document was refused, so no token or container is numbered in it, and
 *  returns how deep it nests within a kept document, zero for none; a large document spans at most
 *  0xFFFFFFFF bytes, so no depth passes 32 bits. */
STRINGZILLA_DEVICE sz_u32_t sz_subdocuments_large_drop_chunk_simt_(sz_subdocuments_large_simt_t const *large,
                                                                   sz_size_t chunk) {
    sz_size_t const slot = sz_subdocuments_slot_simt_(large, (sz_u64_t const *)STRINGZILLA_NULL, chunk);
    sz_i64_t highest;
    if (slot == large->listed) return 0;
    if (large->malformed[slot]) {
        large->tokens[chunk] = 0, large->opens[chunk] = 0;
        return 0;
    }
    highest = (sz_i64_t)(large->depths[chunk] - large->depths[large->firsts[slot]] + (large->extremes[chunk] >> 32));
    return highest > 0 ? (sz_u32_t)highest : 0;
}

/** Lowers the header's @c large_bytes to one of @c large_shares of the batch's bytes once any
 *  document passes both that share and the round's @c large_bytes, so the documents past their
 *  share walk over chunks only in a batch that takes the cooperative walk anyway. */
STRINGZILLA_DEVICE void sz_subdocuments_route_simt_(sz_strings_view_t documents, sz_subdocuments_round_simt_t round) {
    sz_size_t const batch = (sz_size_t)(sz_strings_start_simt_(documents, documents.count) -
                                        sz_strings_start_simt_(documents, 0));
    sz_size_t const share = batch / round.large_shares, floor = sz_max_of_two(round.large_bytes, share);
    for (sz_size_t document = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; document < documents.count;
         document += (sz_size_t)gridDim.x * blockDim.x) {
        sz_size_t const length = sz_strings_length_simt_(documents, document);
        if (length > floor && length <= 0xFFFFFFFFull) round.header->large_bytes = share;
    }
}

/** Counts each listed document's chunks into its slot, none for one at or past @c bound,
 *  and clears its verdict. */
STRINGZILLA_DEVICE void sz_subdocuments_large_lengths_simt_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t slot = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; slot <= large.listed;
         slot += large.threads) {
        sz_bool_t const kept = (sz_bool_t)(slot != large.listed && large.list[2 * slot] < large.bound);
        large.firsts[slot] =
            kept ? sz_size_divide_round_up((sz_size_t)large.list[2 * slot + 1], sz_subdocuments_chunk_bytes_simt_k) : 0;
        if (slot != large.listed) large.malformed[slot] = 0;
    }
}

/** Records each chunk's effect on the escape, quote and scalar carries, for either escape carry it
 *  starts with, marking the first of each document. */
STRINGZILLA_DEVICE void sz_subdocuments_large_summary_simt_(sz_strings_view_t documents,
                                                            sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk <= large.chunks;
         chunk += large.threads) {
        sz_subdocuments_place_simt_t const place = sz_subdocuments_place_simt_(&large, chunk);
        sz_u8_t const *const text = (sz_u8_t const *)sz_strings_start_simt_(documents, place.document);
        sz_size_t const start = (chunk - place.first) * sz_subdocuments_chunk_bytes_simt_k;
        sz_size_t const end = sz_min_of_two(start + sz_subdocuments_chunk_bytes_simt_k, place.length);
        sz_u64_t transfer = chunk == place.first ? 0x81 : 1;
        sz_subdocuments_cursor_simt_t cursor;
        if (place.slot == large.listed) {
            large.transfers[chunk] = 0;
            continue;
        }
        cursor.text = text, cursor.length = place.length, cursor.scalar = 0, cursor.slashes = 0;
        for (sz_u64_t escape = 0; escape != 2; ++escape) {
            cursor.escaped = escape, cursor.in_string = 0;
            for (sz_size_t offset = start; offset < end; offset += 64) sz_subdocuments_load_simt_(&cursor, offset);
            transfer |= (cursor.escaped & 1) << (1 + escape) | (cursor.in_string & 1) << (3 + escape) |
                        sz_subdocuments_scalar_end_simt_(text, start, end, escape) << (5 + escape);
        }
        large.transfers[chunk] = transfer;
    }
}

/** Counts each chunk's tokens and opening brackets, the depth it ends at, and how far its
 *  depth dips and rises, marking its document malformed for a <tt>/</tt> outside strings. */
STRINGZILLA_DEVICE void sz_subdocuments_large_count_simt_(sz_strings_view_t documents,
                                                          sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk <= large.chunks;
         chunk += large.threads) {
        sz_subdocuments_place_simt_t const place = sz_subdocuments_place_simt_(&large, chunk);
        sz_u8_t const *const text = (sz_u8_t const *)sz_strings_start_simt_(documents, place.document);
        sz_size_t const start = (chunk - place.first) * sz_subdocuments_chunk_bytes_simt_k;
        sz_size_t const end = sz_min_of_two(start + sz_subdocuments_chunk_bytes_simt_k, place.length);
        sz_i64_t depth = 0, lowest = 0, highest = 0;
        sz_u64_t tokens = 0, opens = 0;
        sz_subdocuments_cursor_simt_t cursor;
        if (place.slot == large.listed) {
            large.tokens[chunk] = 0, large.opens[chunk] = 0, large.depths[chunk] = 0, large.extremes[chunk] = 0;
            continue;
        }
        sz_subdocuments_chunk_cursor_simt_(&large, &place, text, chunk, &cursor);
        for (sz_size_t offset = start; offset < end; offset += 64) {
            sz_subdocuments_load_simt_(&cursor, offset);
            tokens += (sz_u64_t)sz_u64_popcount_simt_(cursor.pending);
            for (sz_u64_t brackets = cursor.opens | cursor.closes; brackets; brackets &= brackets - 1)
                if (cursor.opens >> sz_u64_ctz_simt_(brackets) & 1)
                    ++opens, ++depth, highest = sz_max_of_two(highest, depth);
                else --depth, lowest = sz_min_of_two(lowest, depth);
        }
        large.tokens[chunk] = tokens, large.opens[chunk] = opens, large.depths[chunk] = (sz_u64_t)depth;
        large.extremes[chunk] = (sz_u64_t)-lowest | (sz_u64_t)highest << 32;
        if (cursor.slashes) large.malformed[place.slot] = 1;
    }
}

/** Refuses a document whose depth dips below zero, counted from its first chunk, ends above it,
 *  ends inside a string, or that the count marked, as no walk accepts one. */
STRINGZILLA_DEVICE void sz_subdocuments_large_check_simt_(sz_subdocuments_round_simt_t round,
                                                          sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk < large.chunks;
         chunk += large.threads) {
        sz_subdocuments_place_simt_t const place = sz_subdocuments_place_simt_(&large, chunk);
        sz_u64_t const base = large.depths[place.first];
        sz_i64_t const depth = (sz_i64_t)(large.depths[chunk] - base);
        sz_u32_t malformed = depth - (sz_i64_t)(large.extremes[chunk] & 0xFFFFFFFFull) < 0;
        if (place.slot == large.listed) continue;
        if (chunk == place.first)
            malformed |= large.depths[place.next] != base || (large.transfers[place.next] >> 3 & 1) != 0 ||
                         large.malformed[place.slot];
        if (malformed) {
            large.malformed[place.slot] = 1;
            atomicMin((unsigned long long *)&round.header->first_malformed, (unsigned long long)place.document);
        }
    }
}

/** Writes each chunk's tokens, and for every container it opens the token, the depth counted from
 *  its document's first chunk, an empty element count, and the parent when the chunk opened that
 *  too, @c sz_subdocuments_outer_container_simt_k when an earlier one did. */
STRINGZILLA_DEVICE void sz_subdocuments_large_tokens_simt_(sz_strings_view_t documents,
                                                           sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk < large.chunks;
         chunk += large.threads) {
        sz_subdocuments_place_simt_t const place = sz_subdocuments_place_simt_(&large, chunk);
        sz_u8_t const *const text = (sz_u8_t const *)sz_strings_start_simt_(documents, place.document);
        sz_size_t const start = (chunk - place.first) * sz_subdocuments_chunk_bytes_simt_k;
        sz_size_t const end = sz_min_of_two(start + sz_subdocuments_chunk_bytes_simt_k, place.length);
        sz_size_t token = large.tokens[chunk], container = large.opens[chunk];
        sz_u32_t depth = (sz_u32_t)(large.depths[chunk] - large.depths[place.first]);
        sz_u32_t current = depth ? sz_subdocuments_outer_container_simt_k : sz_subdocuments_no_container_simt_k;
        sz_subdocuments_cursor_simt_t cursor;
        sz_u32_t inside;
        // A dropped document's chunks own no tokens to write.
        if (token == large.tokens[chunk + 1]) continue;
        sz_subdocuments_chunk_cursor_simt_(&large, &place, text, chunk, &cursor);
        inside = cursor.in_string != 0;
        for (sz_size_t offset = start; offset < end; offset += 64) {
            sz_subdocuments_load_simt_(&cursor, offset);
            for (sz_u64_t pending = cursor.pending; pending; pending &= pending - 1, ++token) {
                sz_size_t const position = offset + sz_u64_ctz_simt_(pending);
                sz_u8_t const byte = text[position];
                sz_u8_t kind;
                if (byte == '"')
                    kind = inside ? sz_subdocuments_token_quote_end_k : sz_subdocuments_token_quote_k, inside ^= 1;
                else if ((byte | 0x20) == '{') {
                    kind = byte == '{' ? sz_subdocuments_token_object_k : sz_subdocuments_token_array_k;
                    large.openers[container] = (sz_u32_t)token, large.minima[container] = depth++;
                    large.parents[container] = current, large.elements[container] = 0;
                    current = (sz_u32_t)container++;
                }
                else if ((byte | 0x20) == '}') {
                    kind = byte == '}' ? sz_subdocuments_token_object_end_k : sz_subdocuments_token_array_end_k;
                    --depth;
                    if (current < sz_subdocuments_outer_container_simt_k) current = large.parents[current];
                    else current = depth ? sz_subdocuments_outer_container_simt_k : sz_subdocuments_no_container_simt_k;
                }
                else if (byte == ':') kind = sz_subdocuments_token_colon_k;
                else if (byte == ',') kind = sz_subdocuments_token_comma_k;
                else kind = sz_subdocuments_token_scalar_k;
                large.positions[token] = (sz_u32_t)position, large.kinds[token] = kind;
            }
        }
    }
}

/** Builds level @c round of the depth minima, each entry the least of @c fanout entries
 *  of the level below. */
STRINGZILLA_DEVICE void sz_subdocuments_large_minima_simt_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    sz_size_t const below = large.minima_offsets[large.round - 1], above = large.minima_offsets[large.round];
    sz_size_t const count = large.minima_offsets[large.round + 1] - above;
    for (sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; index < count; index += large.threads) {
        sz_size_t const first = below + index * sz_subdocuments_minima_fanout_simt_k;
        sz_size_t const last = sz_min_of_two(first + sz_subdocuments_minima_fanout_simt_k, above);
        sz_u32_t least = 0xFFFFFFFFu;
        for (sz_size_t entry = first; entry != last; ++entry) least = sz_min_of_two(least, large.minima[entry]);
        large.minima[above + index] = least;
    }
}

/** Finds the container each chunk starts inside, and the parents its chunk left open, once per
 *  depth, as every container a chunk opens directly inside an earlier chunk's at one depth shares
 *  that parent. A kept document's depths start at zero at its root, so no search passes its root
 *  into an earlier document. */
STRINGZILLA_DEVICE void sz_subdocuments_large_parents_simt_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk < large.chunks;
         chunk += large.threads) {
        sz_subdocuments_place_simt_t const place = sz_subdocuments_place_simt_(&large, chunk);
        sz_size_t const first = large.opens[chunk], last = large.opens[chunk + 1];
        sz_u32_t const depth = (sz_u32_t)(large.depths[chunk] - large.depths[place.first]);
        sz_u32_t cached_depth = 0, cached = sz_subdocuments_no_container_simt_k;
        large.starts[chunk] = depth ? sz_subdocuments_shallower_simt_(&large, first, depth)
                                    : sz_subdocuments_no_container_simt_k;
        for (sz_size_t container = first; container != last; ++container) {
            if (large.parents[container] != sz_subdocuments_outer_container_simt_k) continue;
            if (large.minima[container] != cached_depth)
                cached_depth = large.minima[container],
                cached = sz_subdocuments_shallower_simt_(&large, first, cached_depth);
            large.parents[container] = cached;
        }
    }
}

/** Records where each container closes, and counts the values directly inside it, one atomic per
 *  container a chunk touches. */
STRINGZILLA_DEVICE void sz_subdocuments_large_closes_simt_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk < large.chunks;
         chunk += large.threads) {
        sz_size_t const last = large.tokens[chunk + 1];
        sz_size_t const end = large.tokens[sz_subdocuments_place_simt_(&large, chunk).next];
        sz_size_t container = large.opens[chunk];
        sz_u32_t current = large.starts[chunk], values = 0;
        for (sz_size_t token = large.tokens[chunk]; token != last; ++token) {
            sz_u8_t const kind = large.kinds[token];
            values += sz_subdocuments_token_value_simt_(&large, token, end);
            if (kind > sz_subdocuments_token_array_end_k) continue;
            if (current != sz_subdocuments_no_container_simt_k && values) atomicAdd(&large.elements[current], values);
            values = 0;
            if (kind <= sz_subdocuments_token_array_k) current = (sz_u32_t)container++;
            else if (current != sz_subdocuments_no_container_simt_k)
                large.closers[current] = (sz_u32_t)token, current = large.parents[current];
        }
        if (current != sz_subdocuments_no_container_simt_k && values) atomicAdd(&large.elements[current], values);
    }
}

/** Sums each chunk's values less the values of the containers it closes, so a scan of the sums
 *  counts, before any token, the values of every container still open there. */
STRINGZILLA_DEVICE void sz_subdocuments_large_sums_simt_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk <= large.chunks;
         chunk += large.threads) {
        sz_size_t const last = chunk == large.chunks ? 0 : large.tokens[chunk + 1];
        sz_size_t const end = large.tokens[sz_subdocuments_place_simt_(&large, chunk).next];
        sz_size_t container = large.opens[chunk];
        sz_u32_t current = chunk == large.chunks ? sz_subdocuments_no_container_simt_k : large.starts[chunk];
        sz_u64_t sum = 0;
        for (sz_size_t token = chunk == large.chunks ? 0 : large.tokens[chunk]; token != last; ++token) {
            sz_u8_t const kind = large.kinds[token];
            sum += sz_subdocuments_token_value_simt_(&large, token, end);
            if (kind <= sz_subdocuments_token_array_k) current = (sz_u32_t)container++;
            else if (kind <= sz_subdocuments_token_array_end_k)
                sum -= large.elements[current], current = large.parents[current];
        }
        large.sums[chunk] = sum;
    }
}

/** Records the scanned count just past each container's opening bracket, from which
 *  its elements' positions count. */
STRINGZILLA_DEVICE void sz_subdocuments_large_offsets_simt_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk < large.chunks;
         chunk += large.threads) {
        sz_size_t const last = large.tokens[chunk + 1];
        sz_size_t const end = large.tokens[sz_subdocuments_place_simt_(&large, chunk).next];
        sz_size_t container = large.opens[chunk];
        sz_u32_t current = large.starts[chunk];
        sz_u64_t running = large.sums[chunk];
        for (sz_size_t token = large.tokens[chunk]; token != last; ++token) {
            sz_u8_t const kind = large.kinds[token];
            running += sz_subdocuments_token_value_simt_(&large, token, end);
            if (kind <= sz_subdocuments_token_array_k)
                large.offsets[container] = running, current = (sz_u32_t)container++;
            else if (kind <= sz_subdocuments_token_array_end_k)
                running -= large.elements[current], current = large.parents[current];
        }
    }
}

/** Settles each container's selector, its key's name in an object or its position in an array, and
 *  starts the live sets: the root steps at the root, nothing elsewhere. */
STRINGZILLA_DEVICE void sz_subdocuments_large_selectors_simt_(sz_subdocuments_engine_t engine,
                                                              sz_strings_view_t documents,
                                                              sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x, words = engine.words_count;
    sz_u8_t *const key = large.keys + thread * large.key_bytes;
    for (sz_size_t container = thread; container < large.containers; container += large.threads) {
        sz_u32_t const parent = large.parents[container];
        sz_size_t selector = 0;
        if (parent != sz_subdocuments_no_container_simt_k &&
            large.kinds[large.openers[parent]] == sz_subdocuments_token_object_k) {
            sz_size_t const slot = sz_subdocuments_slot_simt_(&large, large.opens, container);
            sz_u8_t const *const text = (sz_u8_t const *)sz_strings_start_simt_(documents, large.list[2 * slot]);
            selector = sz_subdocuments_member_name_simt_(&engine, &large, text, large.openers[container], key);
        }
        else if (parent != sz_subdocuments_no_container_simt_k)
            selector = (sz_size_t)(large.offsets[container] - 1 - large.offsets[parent]);
        large.selectors[container] = selector;
        for (sz_size_t word = 0; word != words; ++word) {
            sz_u64_t const root = parent == sz_subdocuments_no_container_simt_k ? engine.root_steps[word] : 0;
            large.lives[container * words + word] = root;
            large.lives[(large.containers_count + container) * words + word] = root;
        }
    }
}

/** Gathers into each container the descendant steps live at its ancestors: round zero
 *  takes its parent's, and every later round doubles how far up each one reaches, from one
 *  buffer into the other. */
STRINGZILLA_DEVICE void sz_subdocuments_large_jump_simt_(sz_subdocuments_engine_t engine,
                                                         sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    sz_size_t const words = engine.words_count, containers = large.containers_count;
    sz_size_t const source = (large.round + 1) & 1, target = large.round & 1;
    // Rounds past what the deepest nesting needs would only copy what has settled.
    if (large.round > large.rounds) return;
    for (sz_size_t container = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; container < large.containers;
         container += large.threads) {
        sz_u32_t const jump = large.round ? large.jumps[source * containers + container] : large.parents[container];
        large.jumps[target * containers + container] = large.round && jump != sz_subdocuments_no_container_simt_k
                                                           ? large.jumps[source * containers + jump]
                                                           : jump;
        for (sz_size_t mode = 0; mode != 2; ++mode) {
            sz_u64_t *const gathered = large.carried + ((target * 2 + mode) * containers + container) * words;
            sz_u64_t const *const own = large.carried + ((source * 2 + mode) * containers + container) * words;
            sz_u64_t const *const above = jump == sz_subdocuments_no_container_simt_k
                                              ? (sz_u64_t const *)STRINGZILLA_NULL
                                          : large.round
                                              ? large.carried + ((source * 2 + mode) * containers + jump) * words
                                              : large.lives + (mode * containers + jump) * words;
            for (sz_size_t word = 0; word != words; ++word)
                gathered[word] = (large.round ? own[word] : 0) |
                                 (above ? above[word] & (large.round ? ~0ull : engine.descendant_steps[word]) : 0);
        }
    }
}

/** Advances each container's live sets from its parent's, joined with what its ancestors carry, in
 *  place: a set read before or after its update only grows towards the settled one. */
STRINGZILLA_DEVICE void sz_subdocuments_large_advance_simt_(sz_subdocuments_engine_t engine,
                                                            sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    sz_size_t const words = engine.words_count;
    for (sz_size_t container = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; container < large.containers;
         container += large.threads) {
        sz_u32_t const parent = large.parents[container];
        sz_bool_t element;
        if (parent == sz_subdocuments_no_container_simt_k) continue;
        element = (sz_bool_t)(large.kinds[large.openers[parent]] == sz_subdocuments_token_array_k);
        for (sz_size_t mode = 0; mode != 2; ++mode) {
            sz_u64_t *const live = large.lives + (mode * large.containers_count + container) * words;
            sz_u64_t carry = 0;
            for (sz_size_t word = 0; word != words; ++word)
                live[word] = sz_subdocuments_child_word_simt_(
                    &engine, sz_subdocuments_live_simt_(&large, words, mode, parent),
                    sz_subdocuments_carried_simt_(&large, words, mode, parent), word, &carry, element,
                    large.selectors[container], mode ? large.elements[parent] : 0);
        }
    }
}

/** Walks each chunk's tokens in order, counting into its chunk's slot the matches of every value
 *  and refusing its document at any token the serial walk refuses or when it holds none, or, when
 *  storing, writing the matches from where its document's first match lands. */
STRINGZILLA_DEVICE void sz_subdocuments_large_walk_simt_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                                         sz_subdocuments_round_simt_t round,
                                                         sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x, words = engine.words_count;
    sz_u8_t *const key = large.keys + thread * large.key_bytes;
    for (sz_size_t chunk = thread; chunk <= large.chunks; chunk += large.threads) {
        sz_subdocuments_place_simt_t const place = sz_subdocuments_place_simt_(&large, chunk);
        sz_u8_t const *const text = (sz_u8_t const *)sz_strings_start_simt_(documents, place.document);
        sz_size_t const begin = large.tokens[place.first], end = large.tokens[place.next];
        sz_size_t const last = chunk == large.chunks ? 0 : large.tokens[chunk + 1];
        sz_size_t container = large.opens[chunk], counted = 0;
        sz_size_t emitted = large.storing
                                ? round.counted[place.document] + large.matches[chunk] - large.matches[place.first]
                                : 0;
        sz_u32_t current = chunk == large.chunks ? sz_subdocuments_no_container_simt_k : large.starts[chunk];
        sz_u32_t malformed = !large.storing && place.slot != large.listed && chunk == place.first && begin == end;
        sz_u64_t running = large.sums[chunk];
        for (sz_size_t token = chunk == large.chunks ? 0 : large.tokens[chunk]; token != last; ++token) {
            sz_u8_t const kind = large.kinds[token];
            sz_bool_t const value = sz_subdocuments_token_value_simt_(&large, token, end);
            if (kind == sz_subdocuments_token_quote_end_k) continue;
            if (!large.storing &&
                (current == sz_subdocuments_no_container_simt_k ||
                 sz_subdocuments_continues_simt_(&engine, sz_subdocuments_live_simt_(&large, words, 0, current),
                                                 sz_subdocuments_carried_simt_(&large, words, 0, current))))
                malformed |= !sz_subdocuments_token_valid_simt_(&engine, &large, text, place.length, begin, end, token,
                                                                current);
            if (value) {
                // A container's live set is settled; any other value's is its
                // parent's advanced into it.
                sz_bool_t const rooted = (sz_bool_t)(current == sz_subdocuments_no_container_simt_k);
                sz_bool_t const element = (sz_bool_t)(!rooted && large.kinds[large.openers[current]] ==
                                                                     sz_subdocuments_token_array_k);
                sz_u64_t const *const parent = rooted ? engine.root_steps
                                                      : sz_subdocuments_live_simt_(&large, words, 1, current);
                sz_u64_t const *const parent_carried = rooted
                                                           ? (sz_u64_t const *)STRINGZILLA_NULL
                                                           : sz_subdocuments_carried_simt_(&large, words, 1, current);
                sz_u64_t const *const own = sz_subdocuments_live_simt_(&large, words, 1, container);
                sz_u64_t const *const own_carried = sz_subdocuments_carried_simt_(&large, words, 1, container);
                sz_size_t selector = element ? (sz_size_t)(running - large.offsets[current])
                                             : sz_subdocuments_no_name_k;
                sz_size_t byte_length = STRINGZILLA_SIZE_MAX;
                sz_u64_t carry = 0;
                if (!rooted && !element && kind > sz_subdocuments_token_array_k &&
                    sz_subdocuments_needs_name_simt_(&engine, parent, parent_carried))
                    selector = sz_subdocuments_member_name_simt_(&engine, &large, text, token, key);
                for (sz_size_t word = 0; word != words; ++word) {
                    sz_u64_t const live = kind <= sz_subdocuments_token_array_k
                                              ? own[word] | (own_carried ? own_carried[word] : 0)
                                          : rooted ? parent[word]
                                                   : sz_subdocuments_child_word_simt_(
                                                         &engine, parent, parent_carried, word, &carry, element,
                                                         selector, element ? large.elements[current] : 0);
                    sz_u64_t reported = live & engine.final_steps[word];
                    if (!large.storing) {
                        counted += (sz_size_t)sz_u64_popcount_simt_(reported);
                        continue;
                    }
                    if (reported && byte_length == STRINGZILLA_SIZE_MAX)
                        byte_length = sz_subdocuments_token_length_simt_(&large, text, place.length, token, container);
                    for (; reported; reported &= reported - 1, ++emitted)
                        if (emitted < round.matches_capacity) {
                            sz_match_t *const match = &round.matches[emitted];
                            match->haystack_index = place.document;
                            match->needle_index = engine.steps_paths[word * 64 + sz_u64_ctz_simt_(reported)];
                            match->byte_offset = large.positions[token], match->byte_length = byte_length;
                        }
                }
            }
            if (kind <= sz_subdocuments_token_array_k) current = (sz_u32_t)container++;
            else if (kind <= sz_subdocuments_token_array_end_k)
                running -= large.elements[current], current = large.parents[current];
            running += value;
        }
        if (!large.storing) large.matches[chunk] = counted;
        if (malformed)
            atomicMin((unsigned long long *)&round.header->first_malformed, (unsigned long long)place.document);
    }
}

/** Writes each listed document's matches, the scanned matches of its chunks, into its count. */
STRINGZILLA_DEVICE void sz_subdocuments_large_finish_simt_(sz_subdocuments_round_simt_t round,
                                                           sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t slot = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; slot < large.listed;
         slot += large.threads) {
        sz_size_t const document = (sz_size_t)large.list[2 * slot];
        sz_size_t const found = (sz_size_t)(large.matches[large.firsts[slot + 1]] - large.matches[large.firsts[slot]]);
        if (round.counted) round.counted[document] = found;
        else round.counts[document * round.counts_stride] = found;
    }
}

/** Drops the chunks of every refused document and publishes the deepest any kept document nests,
 *  a chunk per thread, with an atomic per chunk. */
STRINGZILLA_DEVICE void sz_subdocuments_large_drop_simt_(sz_subdocuments_round_simt_t round,
                                                         sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_settle_simt_(&large);
    for (sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; chunk < large.chunks;
         chunk += large.threads) {
        sz_u32_t const highest = sz_subdocuments_large_drop_chunk_simt_(&large, chunk);
        if (highest) atomicMax((unsigned long long *)&round.header->deepest, (unsigned long long)highest);
    }
}

#pragma endregion Kernels

/*  What each vendor's host side shares: the launches of a call and the checks before them, which
 *  take the vendor's own runtime steps and the figures of its device as arguments. */
#pragma region Launches

/** The kernels a tier's rounds launch, and the capability its engines record. */
typedef struct sz_subdocuments_entry_points_simt_t {

    /** Scans the counts in place, as @ref sz_subdocuments_scan_tile_simt_ does. */
    void const *scan;

    /** Drops refused documents' chunks and publishes the deepest nesting, as
     *  @ref sz_subdocuments_large_drop_simt_ does. */
    void const *large_drop;

    /** Walks each XML document with a thread, as @ref sz_subdocuments_walk_documents_simt_ does. */
    void const *walk;

    /** Walks each JSON document with 32 lanes, as @ref sz_subdocuments_walk_documents_simt_ does,
     *  sparsely and then densely, for launches of every walker the device holds; one kernel twice
     *  on a tier with no denser one. */
    void const *warp_walk;
    void const *warp_walk_dense;

    /** Marks the documents a counting walk found a match in, as @ref sz_subdocuments_contains_simt_
     *  does. */
    void const *contains;

    /** Writes the call's verdicts into the caller's words, as @ref sz_subdocuments_publish_simt_
     *  does. */
    void const *publish;

    /** Settles the round's @c large_bytes, then the passes over the large documents' chunks in
     *  launch order, each as its @c _simt_ body in <tt>subdocuments/kernels.cuh</tt> runs it. */
    void const *route;
    void const *large_lengths;
    void const *large_summary;
    void const *large_count;
    void const *large_check;
    void const *large_tokens;
    void const *large_minima;
    void const *large_parents;
    void const *large_closes;
    void const *large_sums;
    void const *large_offsets;
    void const *large_selectors;
    void const *large_jump;
    void const *large_advance;
    void const *large_walk;
    void const *large_finish;

    /** The three launches of a scan over the large documents' chunks, as
     *  @ref sz_subdocuments_large_reduce_simt_ and the two after it run them. */
    void const *large_reduce;
    void const *large_carry;
    void const *large_apply;

    /** Blocks each cluster of the counts scan spans, one where it launches without clusters. */
    sz_size_t cluster_blocks;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_subdocuments_entry_points_simt_t;

/** Walkers among @p resident_threads of a device: 32 lanes each in JSON, a thread each in XML. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_walkers_simt_(sz_subdocuments_engine_t const *engine,
                                                           sz_size_t resident_threads) {
    return resident_threads / (engine->format == sz_subdocuments_json_k ? 32 : 1);
}

/** Blocks of a grid-strided launch over @p items, at most the device's resident ones. */
STRINGZILLA_INLINE unsigned sz_subdocuments_grid_simt_(sz_size_t items, sz_size_t resident_threads) {
    sz_size_t const resident = resident_threads / sz_subdocuments_threads_per_block_simt_k;
    return (unsigned)sz_min_of_two(
        sz_max_of_two(sz_size_divide_round_up(items, sz_subdocuments_threads_per_block_simt_k), (sz_size_t)1),
        resident);
}

/** Points @p round into @p workspace as @p plan lays it out: the header, the counts, the list of
 *  deep documents, the list of large ones and where each one's matches are staged among @p count,
 *  then the key buffers of the threads, a word per tile of the matches scan, their staged matches,
 *  and their stacks. */
STRINGZILLA_INLINE void sz_subdocuments_round_simt_(void *workspace, sz_size_t count,
                                                    sz_subdocuments_plan_simt_t const *plan,
                                                    sz_subdocuments_round_simt_t *round) {
    sz_ptr_t const block = (sz_ptr_t)workspace;
    sz_size_t const counted = sizeof(sz_subdocuments_header_simt_t), deep = counted + (count + 1) * sizeof(sz_size_t);
    sz_size_t const large = deep + count * sizeof(sz_u64_t);
    round->header = (sz_subdocuments_header_simt_t *)block;
    round->counted = round->counts ? (sz_size_t *)STRINGZILLA_NULL : (sz_size_t *)sz_advance_bytes_(block, counted);
    round->deep = (sz_u64_t *)sz_advance_bytes_(block, deep),
    round->large = (sz_u64_t *)sz_advance_bytes_(block, large);
    round->staged = (sz_u64_t *)sz_advance_bytes_(block, large + 2 * count * sizeof(sz_u64_t));
    round->keys = (sz_u64_t *)sz_advance_bytes_(block, large + 3 * count * sizeof(sz_u64_t));
    round->states = (sz_u64_t *)sz_advance_bytes_(block, plan->staging) - sz_chain_tiles_max_k;
    round->staging = (sz_match_t *)sz_advance_bytes_(block, plan->staging),
    round->stacks = (sz_u64_t *)sz_advance_bytes_(block, plan->stacks);
    round->stacks_bytes = plan->stacks_bytes, round->large_chunks = plan->chunks;
}

/** Launches one walk over @p round 's items, a warp each for JSON and a thread each for XML; the
 *  dense warp walk once there are as many walkers as the device holds warps. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_launch_simt_(sz_subdocuments_engine_t const *engine,
                                                            sz_strings_view_t const *documents,
                                                            sz_subdocuments_round_simt_t const *round,
                                                            sz_subdocuments_entry_points_simt_t const *entry_points,
                                                            sz_size_t resident_threads, sz_launch_simt_t launch,
                                                            sz_stream_t stream) {
    sz_subdocuments_engine_t launched_engine = sz_subdocuments_engine_on_device_(engine);
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    sz_bool_t const warps = (sz_bool_t)(engine->format == sz_subdocuments_json_k);
    void *arguments[3];
    dim3 grid, block;
    arguments[0] = &launched_engine, arguments[1] = &launched_documents, arguments[2] = &launched_round;
    grid.x = (unsigned)sz_size_divide_round_up(round->threads * (warps ? 32 : 1),
                                               sz_subdocuments_threads_per_block_simt_k);
    grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    sz_bool_t const dense = (sz_bool_t)(round->threads * 32 >= resident_threads);
    return launch(!warps  ? entry_points->walk
                  : dense ? entry_points->warp_walk_dense
                          : entry_points->warp_walk,
                  grid, block, arguments, 0, stream);
}

/** Routes @p documents: settles the header's @c large_bytes, which every walk then reads. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_launch_route_simt_(
    sz_strings_view_t const *documents, sz_subdocuments_round_simt_t const *round,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_size_t resident_threads, sz_launch_simt_t launch,
    sz_stream_t stream) {
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    void *arguments[2];
    dim3 grid, block;
    arguments[0] = &launched_documents, arguments[1] = &launched_round;
    grid.x = sz_subdocuments_grid_simt_(documents->count, resident_threads), grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return launch(entry_points->route, grid, block, arguments, 0, stream);
}

/** Launches cooperative @p kernel over @p blocks blocks with @p arguments. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_launch_simt_(void const *kernel, sz_size_t blocks,
                                                                  void **arguments, sz_launch_simt_t launch,
                                                                  sz_stream_t stream) {
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return launch(kernel, grid, block, arguments, 0, stream);
}

/** Scans the @p count values at @p values in place, exclusively, in three launches: summing them,
 *  or composing the chunks' effects on the carries when @p compose is set. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_scan_simt_(sz_subdocuments_large_simt_t *large, sz_u64_t *values,
                                                                sz_size_t count, sz_u32_t compose,
                                                                sz_subdocuments_entry_points_simt_t const *entry_points,
                                                                sz_launch_simt_t launch, sz_stream_t stream) {
    void *arguments[1];
    sz_status_t status;
    large->scanned = values, large->scanned_count = count, large->compose = compose;
    large->scan_tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_subdocuments_threads_per_block_simt_k),
                                      (sz_size_t)sz_subdocuments_scan_tiles_simt_k);
    arguments[0] = large;
    status = sz_subdocuments_large_launch_simt_(entry_points->large_reduce, large->scan_tiles, arguments, launch,
                                                stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_carry, 1, arguments, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_apply, large->scan_tiles, arguments, launch,
                                                    stream);
    return status;
}

/** Launches the walk of @p large over @p round 's documents, counting or storing as @p large is. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_launch_large_walk_simt_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents,
    sz_subdocuments_round_simt_t const *round, sz_subdocuments_large_simt_t const *large,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_subdocuments_engine_t launched_engine = sz_subdocuments_engine_on_device_(engine);
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    sz_subdocuments_large_simt_t launched_large = *large;
    void *arguments[4];
    arguments[0] = &launched_engine, arguments[1] = &launched_documents, arguments[2] = &launched_round;
    arguments[3] = &launched_large;
    return sz_subdocuments_large_launch_simt_(
        entry_points->large_walk, large->threads / sz_subdocuments_threads_per_block_simt_k, arguments, launch, stream);
}

/** Walks every document the header lists for chunks, below its first malformed one, as one
 *  pipeline over the arrays @p plan lays out from its @c region on: counts their matches into
 *  their counts, refusing each where the serial walk would, and leaves @p large for a storing walk
 *  to rerun. Every launch spans the most the workspace holds, and each reads from the header and
 *  the scans how much the call has. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_simt_(sz_subdocuments_engine_t const *engine,
                                                           sz_strings_view_t const *documents,
                                                           sz_subdocuments_round_simt_t const *round,
                                                           sz_subdocuments_plan_simt_t const *plan, sz_size_t count,
                                                           sz_subdocuments_large_simt_t *large,
                                                           sz_subdocuments_entry_points_simt_t const *entry_points,
                                                           sz_launch_simt_t launch, sz_stream_t stream) {
    sz_size_t const blocks = plan->large_threads / sz_subdocuments_threads_per_block_simt_k;
    sz_size_t const iterations = sz_subdocuments_longest_path_(engine), chunks = plan->chunks;
    sz_size_t const containers = chunks * sz_subdocuments_chunk_bytes_simt_k / 2;
    sz_subdocuments_engine_t launched_engine = sz_subdocuments_engine_on_device_(engine);
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    void *with_documents[2], *with_round[2], *with_engine[2], *with_text[3], *alone[1];
    sz_size_t level, iteration, jump, rounds = 0;
    sz_status_t status;
    sz_subdocuments_large_layout_simt_(engine, (sz_ptr_t)round->header + plan->region, count, chunks,
                                       plan->large_threads, round->key_bytes,
                                       chunks * sz_subdocuments_chunk_bytes_simt_k, containers, large);
    large->header = round->header, large->list = round->large, large->storing = 0, large->carried_buffer = 0;
    with_documents[0] = &launched_documents, with_documents[1] = large;
    with_round[0] = &launched_round, with_round[1] = large;
    with_engine[0] = &launched_engine, with_engine[1] = large;
    with_text[0] = &launched_engine, with_text[1] = &launched_documents, with_text[2] = large;
    alone[0] = large;

    // Each document's first chunk and the chunks' carries, then their tokens, containers and
    // depths, numbered by scans past the documents their depths or quotes refuse.
    status = sz_subdocuments_large_launch_simt_(entry_points->large_lengths, blocks, alone, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->firsts, count + 1, 0, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_summary, blocks, with_documents, launch,
                                                    stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->transfers, chunks + 1, 1, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_count, blocks, with_documents, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->depths, chunks + 1, 0, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_check, blocks, with_round, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_drop, blocks, with_round, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->tokens, chunks + 1, 0, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->opens, chunks + 1, 0, entry_points, launch, stream);

    // Tokens and containers, the parents the pyramid of minima finds, closes,
    // element counts and positions.
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_tokens, blocks, with_documents, launch, stream);
    for (level = 1; status == sz_success_k && level != large->levels; ++level)
        large->round = level,
        status = sz_subdocuments_large_launch_simt_(entry_points->large_minima, blocks, alone, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_parents, blocks, alone, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_closes, blocks, alone, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_sums, blocks, alone, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->sums, chunks + 1, 0, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_offsets, blocks, alone, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_selectors, blocks, with_text, launch, stream);

    // Live sets advance once per step of the longest path, each time after gathering what
    // ancestors carry, in as many rounds as the deepest container the workspace holds needs; the
    // launches read how deep the call nests and skip the rounds past it.
    while ((sz_size_t)1 << rounds < containers) ++rounds;
    for (iteration = 0; status == sz_success_k && iteration <= iterations; ++iteration) {
        for (jump = 0; large->descendants && status == sz_success_k && jump <= rounds; ++jump)
            large->round = jump,
            status = sz_subdocuments_large_launch_simt_(entry_points->large_jump, blocks, with_engine, launch, stream);
        if (status == sz_success_k && iteration != iterations)
            status = sz_subdocuments_large_launch_simt_(entry_points->large_advance, blocks, with_engine, launch,
                                                        stream);
    }

    // Counting checks every token and scans the matches, from which storing walks again.
    if (status == sz_success_k)
        status = sz_subdocuments_launch_large_walk_simt_(engine, documents, round, large, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_simt_(large, large->matches, chunks + 1, 0, entry_points, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_simt_(entry_points->large_finish, blocks, with_round, launch, stream);
    return status;
}

/** Writes the header's verdicts into the caller's @p malformed_index and @p overflow words. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_launch_publish_simt_(
    sz_subdocuments_round_simt_t const *round, sz_size_t count, sz_size_t *malformed_index, sz_size_t *overflow,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_subdocuments_header_simt_t *header = round->header;
    sz_size_t documents_count = count;
    void *arguments[4];
    dim3 grid, block;
    arguments[0] = &header, arguments[1] = &documents_count, arguments[2] = &malformed_index;
    arguments[3] = &overflow;
    grid.x = 1, grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return launch(entry_points->publish, grid, block, arguments, 0, stream);
}

/** Writes the verdicts of a call over no documents, none malformed and nothing past the workspace,
 *  and the one boundary of @p matches_offsets when given. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_empty_simt_(sz_size_t *matches_offsets, sz_size_t *malformed_index,
                                                           sz_size_t *overflow, sz_fill_simt_t fill,
                                                           sz_stream_t stream) {
    sz_status_t status = matches_offsets ? fill(matches_offsets, sizeof(sz_size_t), 0, stream) : sz_success_k;
    if (status == sz_success_k) status = fill(malformed_index, sizeof(sz_size_t), 0, stream);
    return status == sz_success_k ? fill(overflow, sizeof(sz_size_t), 0, stream) : status;
}

/**
 *  @brief Marks every document holding a match into @p contained, counts every document into
 *      @p counts, or, with both null, finds every match into @p matches and @p matches_offsets,
 *      out of @p workspace, enqueueing everything and reading nothing back.
 *
 *  The second launch, the cooperative walk and the storing walks run whatever the first finds,
 *  each reading from the header what it has to do, and the last launch writes the first malformed
 *  document and the overflow into the caller's words.
 *
 *  @param[in] resident_threads Threads the device keeps resident, which walkers and grids scale by.
 *  @param[in] launch_scan Launches the counts scan, in the clusters @p entry_points name.
 */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_walks_simt_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t *contained, sz_size_t *counts,
    sz_size_t counts_stride, sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_size_t resident_threads, sz_fill_simt_t fill,
    sz_launch_simt_t launch, sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_size_t const count = documents->count, walkers = sz_subdocuments_walkers_simt_(engine, resident_threads);
    sz_subdocuments_plan_simt_t plan;
    sz_subdocuments_round_simt_t round;
    sz_subdocuments_large_simt_t large;
    if (!count) return sz_subdocuments_empty_simt_(matches_offsets, malformed_index, overflow, fill, stream);
    sz_status_t status = sz_subdocuments_plan_fit_simt_(engine, count, workspace_bytes, walkers, resident_threads,
                                                        &plan);
    if (status != sz_success_k) return status;

    round.counts = counts, round.counts_stride = counts_stride, round.matches_offsets = matches_offsets;
    round.matches = matches, round.matches_capacity = matches_capacity;
    round.key_bytes = sz_subdocuments_key_bytes_(engine), round.items = count, round.threads = plan.threads;
    round.frames = sz_subdocuments_frames_simt_k, round.frame_words = sz_subdocuments_frame_words_simt_(engine);
    round.listed = 0, round.storing = 0;
    // Filters, XML and a workspace holding no chunks keep every document on one walker.
    round.large_bytes = plan.chunks ? (sz_size_t)sz_subdocuments_large_bytes_simt_k : STRINGZILLA_SIZE_MAX;
    round.large_shares = sz_max_of_two(walkers / sz_subdocuments_large_walkers_simt_k, (sz_size_t)1);
    // A search stages each walker's matches as it counts, so storing moves them, not walking again.
    round.staging_capacity = !contained && !counts ? plan.staging_capacity : 0;
    sz_subdocuments_round_simt_(workspace, count, &plan, &round);

    // The first malformed document and the routing bytes start at all ones, every count at zero.
    status = fill(round.header, sizeof(sz_subdocuments_header_simt_t), 0, stream);
    if (status == sz_success_k) status = fill(round.header, 2 * sizeof(sz_u64_t), 0xFF, stream);
    if (status == sz_success_k && round.large_bytes != STRINGZILLA_SIZE_MAX)
        status = sz_subdocuments_launch_route_simt_(documents, &round, entry_points, resident_threads, launch, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_launch_simt_(engine, documents, &round, entry_points, resident_threads, launch,
                                              stream);

    // The listed documents walk again side by side, on stacks as deep as the deepest needs.
    round.listed = 1;
    if (status == sz_success_k)
        status = sz_subdocuments_launch_simt_(engine, documents, &round, entry_points, resident_threads, launch,
                                              stream);
    // The large documents walk over chunks together, past none already known malformed, after the
    // stacks of both launches, so storing reruns those while keeping their arrays.
    if (status == sz_success_k && plan.chunks)
        status = sz_subdocuments_large_simt_(engine, documents, &round, &plan, count, &large, entry_points, launch,
                                             stream);

    if (status == sz_success_k && contained) {
        sz_size_t documents_count = count;
        void *arguments[3];
        dim3 grid, block;
        arguments[0] = &round.counted, arguments[1] = &contained, arguments[2] = &documents_count;
        grid.x = sz_subdocuments_grid_simt_(count, resident_threads), grid.y = 1, grid.z = 1;
        block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
        status = launch(entry_points->contains, grid, block, arguments, 0, stream);
    }
    // Counts scan into each document's first match, the total after them, and every walk stores.
    if (status == sz_success_k && !contained && !counts) {
        sz_size_t const tiles = sz_min_of_two(
            sz_size_divide_round_up(count + 1, sz_subdocuments_threads_per_block_simt_k),
            (sz_size_t)sz_chain_tiles_max_k);
        sz_size_t values_count = count + 1, elements_per_tile = sz_size_divide_round_up(count + 1, tiles);
        sz_size_t *values = round.counted, *chain = (sz_size_t *)&round.header->chain;
        void *arguments[5];
        dim3 grid, block;
        arguments[0] = &values, arguments[1] = &values_count, arguments[2] = &elements_per_tile, arguments[3] = &chain;
        arguments[4] = &round.states;
        grid.x = (unsigned)(sz_size_divide_round_up(tiles, entry_points->cluster_blocks) *
                            entry_points->cluster_blocks);
        grid.y = 1, grid.z = 1;
        block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
        status = fill(round.counted + count, sizeof(sz_size_t), 0, stream);
        if (status == sz_success_k) status = fill(round.states, tiles * sizeof(sz_u64_t), 0, stream);
        if (status == sz_success_k) status = launch_scan(entry_points->scan, grid, block, arguments, 0, stream);
        round.storing = 1, round.listed = 0;
        if (status == sz_success_k)
            status = sz_subdocuments_launch_simt_(engine, documents, &round, entry_points, resident_threads, launch,
                                                  stream);
        round.listed = 1;
        if (status == sz_success_k)
            status = sz_subdocuments_launch_simt_(engine, documents, &round, entry_points, resident_threads, launch,
                                                  stream);
        if (status == sz_success_k && plan.chunks)
            large.storing = 1, status = sz_subdocuments_launch_large_walk_simt_(engine, documents, &round, &large,
                                                                                entry_points, launch, stream);
    }
    if (status == sz_success_k)
        status = sz_subdocuments_launch_publish_simt_(&round, count, malformed_index, overflow, entry_points, launch,
                                                      stream);
    return status;
}

/** Compiles @p paths into the host blocks of @p engine for the tier whose @p entry_points its
 *  rounds launch, leaving the device copies to the vendor. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_engine_prepare_simt_(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_allocator_t host;
    sz_status_t status;
    memset(engine, 0, sizeof(*engine));
    if (allocator) host = *allocator;
    else if ((status = sz_allocator_init_heap(&host)) != sz_success_k) return status;
    status = sz_subdocuments_engine_compile_(engine, paths, format, options, malformed_index, entry_points->capability,
                                             &host, stream);
    if (status != sz_success_k) return status;
    // `match()` and `search()` walk the forward DFA, which a pattern set past
    // its state budget lacks.
    if (engine->regex.patterns_count && !engine->regex.forward_rows) {
        sz_subdocuments_engine_free_(engine, stream);
        return sz_device_code_mismatch_k;
    }
    return sz_success_k;
}

/** The workspace of a call over up to @p documents_count documents of @p documents_bytes: the plan
 *  for them all, and the plan for empty ones, whose stacks seat the first launch alone. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_workspace_simt_(sz_subdocuments_engine_t const *engine,
                                                               sz_size_t documents_count, sz_size_t documents_bytes,
                                                               sz_workspace_t *workspace, sz_size_t resident_threads,
                                                               sz_memory_accessible_simt_t memory_accessible) {
    if (!engine->steps_count) return sz_missing_kernel_k;
    if (!memory_accessible(engine->tables.device, engine->tables.bytes)) return sz_device_memory_mismatch_k;
    sz_size_t const walkers = sz_subdocuments_walkers_simt_(engine, resident_threads);
    sz_size_t const fastest_bytes =
        sz_subdocuments_plan_simt_(engine, documents_count, documents_bytes, walkers, resident_threads).bytes;
    if (fastest_bytes == STRINGZILLA_SIZE_MAX) return sz_unexpected_dimensions_k;
    sz_workspace_fill_device_(workspace, fastest_bytes,
                              sz_subdocuments_plan_simt_(engine, documents_count, 0, walkers, resident_threads).bytes,
                              0);
    return sz_success_k;
}

/** Refuses an empty or unreachable engine, null or unreachable verdict words, and a null,
 *  misaligned, short or unreachable workspace, before any launch, even for no documents, as
 *  every tier does. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_open_simt_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_size_t *malformed_index,
    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes, sz_size_t resident_threads,
    sz_memory_accessible_simt_t memory_accessible, sz_strings_accessible_simt_t strings_accessible) {
    if (!engine->steps_count) return sz_missing_kernel_k;
    if (!malformed_index || !overflow || !workspace ||
        sz_subdocuments_plan_simt_(engine, documents->count, 0, sz_subdocuments_walkers_simt_(engine, resident_threads),
                                   resident_threads)
                .bytes > workspace_bytes)
        return sz_unexpected_dimensions_k;
    if (!memory_accessible(engine->tables.device, engine->tables.bytes) ||
        (documents->count && !strings_accessible(documents)) ||
        !memory_accessible(malformed_index, sizeof(sz_size_t)) || !memory_accessible(overflow, sizeof(sz_size_t)) ||
        !memory_accessible(workspace, workspace_bytes))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

/** Checks the arguments of a call marking the documents that hold a match. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_contains_check_simt_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t const *contained,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_size_t resident_threads, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible) {
    sz_status_t const status = sz_subdocuments_open_simt_(engine, documents, malformed_index, overflow, workspace,
                                                          workspace_bytes, resident_threads, memory_accessible,
                                                          strings_accessible);
    if (status != sz_success_k) return status;
    if (documents->count && !memory_accessible(contained, sz_size_divide_round_up(documents->count, 8)))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Checks the arguments of a counting call, reporting the entries from one count to the next. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_counts_check_simt_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_size_t const *counts,
    sz_size_t counts_stride, sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_size_t resident_threads, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible, sz_size_t *counts_stride_entries) {
    sz_status_t status = sz_stride_entries_(counts_stride, sizeof(sz_size_t), 1, counts_stride_entries);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_open_simt_(engine, documents, malformed_index, overflow, workspace, workspace_bytes,
                                        resident_threads, memory_accessible, strings_accessible);
    if (status != sz_success_k || !documents->count) return status;
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(documents->count - 1, *counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    if (!memory_accessible(counts, counts_entries * sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Checks the arguments of a call storing the matches. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_search_check_simt_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_match_t const *matches,
    sz_size_t matches_capacity, sz_size_t const *matches_offsets, sz_size_t *malformed_index, sz_size_t *overflow,
    void *workspace, sz_size_t workspace_bytes, sz_size_t resident_threads,
    sz_memory_accessible_simt_t memory_accessible, sz_strings_accessible_simt_t strings_accessible) {
    sz_status_t const status = sz_subdocuments_open_simt_(engine, documents, malformed_index, overflow, workspace,
                                                          workspace_bytes, resident_threads, memory_accessible,
                                                          strings_accessible);
    if (status != sz_success_k) return status;
    if (!memory_accessible(matches_offsets,
                           sz_size_saturating_mul(sz_size_saturating_add(documents->count, 1), sizeof(sz_size_t))) ||
        (matches_capacity && !memory_accessible(matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)))))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

#pragma endregion Launches

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_SUBDOCUMENTS_KERNELS_CUH_
