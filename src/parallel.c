/**
 *  @file src/parallel.c
 *  @author Ash Vardanian
 *  @date September 30, 2026
 *  @brief Tile-parallel execution for StringZilla language bindings.
 *
 *  One shared tile counter drives every backend, so dynamic scheduling and the thread-count cap
 *  behave identically no matter which pool runs the tiles.
 */

/** Opens @c sched_getaffinity and @c CPU_COUNT, which glibc and musl hide outside GNU sources. */
#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "parallel.h" // `sz_status_t`, `sz_tile_body_t`

#if STRINGZILLA_OS_APPLE_
#include <dispatch/dispatch.h> // `dispatch_apply_f`, part of libSystem
#include <unistd.h>            // `sysconf`
#elif STRINGZILLA_OS_WINDOWS_
#include <winsock2.h> // First, so `<windows.h>` leaves out Winsock 1.1
#include <windows.h>  // `CreateThreadpoolWork`, part of kernel32
#else
#include <sched.h>  // `CPU_COUNT_S`
#include <unistd.h> // `syscall`, `sysconf`
#if STRINGZILLA_OS_LINUX_
#include <sys/syscall.h> // `SYS_sched_getaffinity`
#endif
#if defined(_OPENMP)
#include <omp.h> // `omp_get_thread_num`
#else
#include <pthread.h> // `pthread_create`, `pthread_join`
#include <stdlib.h>  // `malloc`, `free`
#endif
#endif

/** OpenMP schedules tiles itself, so the counter below is for the other pools. */
#if !STRINGZILLA_OS_APPLE_ && !STRINGZILLA_OS_WINDOWS_ && defined(_OPENMP)
#define STRINGZILLA_PARALLEL_VIA_OPENMP 1
#else
#define STRINGZILLA_PARALLEL_VIA_OPENMP 0
#endif

#if !STRINGZILLA_PARALLEL_VIA_OPENMP

#pragma region Tile Queue

/** Tiles remaining, the body that consumes them, the next worker index, and the first failure. */
typedef struct sz_tile_queue_t {
    sz_tile_body_t body;
    void *context;
    sz_size_t tile_count;
#if defined(_MSC_VER)
    volatile long long next_tile;
    volatile long long next_worker;
    volatile long failure;
#else
    sz_size_t next_tile;
    sz_size_t next_worker;
    sz_status_t failure;
#endif
} sz_tile_queue_t;

/** Claim a worker index, then claim and run tiles until the queue is empty or some tile failed,
 *  keeping the first failure. Safe to call from every worker at once, once per worker. */
static void sz_tile_queue_drain_(sz_tile_queue_t *queue) {
#if defined(_MSC_VER)
    sz_size_t const worker_index = (sz_size_t)_InterlockedExchangeAdd64(&queue->next_worker, 1);
#else
    sz_size_t const worker_index = __atomic_fetch_add(&queue->next_worker, 1, __ATOMIC_RELAXED);
#endif
    for (;;) {
#if defined(_MSC_VER)
        if (queue->failure != sz_success_k) return;
        sz_size_t const tile_index = (sz_size_t)_InterlockedExchangeAdd64(&queue->next_tile, 1);
#else
        if (__atomic_load_n(&queue->failure, __ATOMIC_RELAXED) != sz_success_k) return;
        sz_size_t const tile_index = __atomic_fetch_add(&queue->next_tile, 1, __ATOMIC_RELAXED);
#endif
        if (tile_index >= queue->tile_count) return;
        sz_status_t const status = queue->body(tile_index, worker_index, queue->context);
        if (status == sz_success_k) continue;
#if defined(_MSC_VER)
        _InterlockedCompareExchange(&queue->failure, (long)status, (long)sz_success_k);
#else
        sz_status_t expected = sz_success_k;
        __atomic_compare_exchange_n(&queue->failure, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
        return;
    }
}

#pragma endregion Tile Queue

#endif // !STRINGZILLA_PARALLEL_VIA_OPENMP

#pragma region Platform Pools

#if STRINGZILLA_OS_APPLE_

/** The queue hands out worker indices as on the other pools, so libdispatch's own goes unused. */
static void sz_tile_worker_dispatch_(void *context, size_t worker_index) {
    sz_unused_(worker_index);
    sz_tile_queue_drain_((sz_tile_queue_t *)context);
}

#elif STRINGZILLA_OS_WINDOWS_

static void CALLBACK sz_tile_worker_threadpool_(PTP_CALLBACK_INSTANCE instance, PVOID context, PTP_WORK work) {
    sz_unused_(instance);
    sz_unused_(work);
    sz_tile_queue_drain_((sz_tile_queue_t *)context);
}

#elif !STRINGZILLA_PARALLEL_VIA_OPENMP

static void *sz_tile_worker_posix_(void *queue) {
    sz_tile_queue_drain_((sz_tile_queue_t *)queue);
    return NULL;
}

#endif

sz_size_t sz_parallel_concurrency(void) {
#if STRINGZILLA_OS_WINDOWS_
    DWORD const count = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return count ? (sz_size_t)count : 1;
#elif STRINGZILLA_OS_LINUX_
    // A `taskset` or cgroup mask narrows the processors this process may run on below those online.
    // The raw call returns the kernel cpumask's size, past a `cpu_set_t`'s 1,024 ids, and its bits.
    unsigned long allowed[8192 / (8 * sizeof(unsigned long))];
    long const copied = syscall(SYS_sched_getaffinity, 0, sizeof(allowed), allowed);
    if (copied > 0) return (sz_size_t)CPU_COUNT_S((size_t)copied, (cpu_set_t *)allowed);
    long const count = sysconf(_SC_NPROCESSORS_ONLN);
    return count > 0 ? (sz_size_t)count : 1;
#elif defined(_SC_NPROCESSORS_ONLN)
    long const count = sysconf(_SC_NPROCESSORS_ONLN);
    return count > 0 ? (sz_size_t)count : 1;
#else
    return 1;
#endif
}

sz_size_t sz_parallel_tile_start(sz_size_t tile_index, sz_size_t threads, sz_size_t count, sz_size_t granule) {
    sz_size_t const round = tile_index / threads, step = tile_index % threads;
    sz_size_t const left = round < sizeof(sz_size_t) * 8 ? count >> round : 0;
    sz_size_t const half = left - left / 2;
    if (!left) return count;
    // Splitting the product keeps it from wrapping for any count
    return (count - left + half / threads * step + half % threads * step / threads) / granule * granule;
}

sz_status_t sz_parallel_for_tiles(sz_size_t tile_count, sz_size_t threads, sz_tile_body_t body, void *context) {
    if (!tile_count) return sz_success_k;
    if (threads == 0) threads = sz_parallel_concurrency();
    if (threads > tile_count) threads = tile_count;

    // A single worker needs no pool, no atomics, and no launch latency.
    if (threads <= 1) {
        for (sz_size_t tile_index = 0; tile_index < tile_count; ++tile_index) {
            sz_status_t const status = body(tile_index, 0, context);
            if (status != sz_success_k) return status;
        }
        return sz_success_k;
    }

#if STRINGZILLA_PARALLEL_VIA_OPENMP
    // OpenMP's own dynamic queue beats draining a shared counter.
    sz_status_t failure = sz_success_k;
    long long const tile_limit = (long long)tile_count;
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)threads)
    for (long long tile_index = 0; tile_index < tile_limit; ++tile_index) {
        if (__atomic_load_n(&failure, __ATOMIC_RELAXED) != sz_success_k) continue;
        sz_status_t const status = body((sz_size_t)tile_index, (sz_size_t)omp_get_thread_num(), context);
        sz_status_t expected = sz_success_k;
        if (status != sz_success_k)
            __atomic_compare_exchange_n(&failure, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    return failure;
#else
    sz_tile_queue_t queue;
    queue.body = body;
    queue.context = context;
    queue.tile_count = tile_count;
    queue.next_tile = 0;
    queue.next_worker = 0;
    queue.failure = sz_success_k;

#if STRINGZILLA_OS_APPLE_
    dispatch_apply_f((size_t)threads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &queue,
                     sz_tile_worker_dispatch_);
#elif STRINGZILLA_OS_WINDOWS_
    PTP_WORK work = CreateThreadpoolWork(sz_tile_worker_threadpool_, &queue, NULL);
    if (work) {
        // The calling thread takes a share too, so only the extra workers are submitted.
        for (sz_size_t worker = 1; worker < threads; ++worker) SubmitThreadpoolWork(work);
        sz_tile_queue_drain_(&queue);
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        CloseThreadpoolWork(work);
    }
    else sz_tile_queue_drain_(&queue); // Out of pool resources — the caller still needs the result
#else
    // The calling thread takes a share too, so only the extra workers get threads of their own.
    // Any that fail to start, or all when the handles get no memory, leave their tiles to the rest.
    pthread_t *workers = (pthread_t *)malloc((threads - 1) * sizeof(pthread_t));
    sz_size_t started = 0;
    if (workers)
        while (started + 1 < threads && pthread_create(&workers[started], NULL, sz_tile_worker_posix_, &queue) == 0)
            ++started;
    sz_tile_queue_drain_(&queue);
    for (sz_size_t worker = 0; worker != started; ++worker) pthread_join(workers[worker], NULL);
    free(workers);
#endif
    return (sz_status_t)queue.failure;
#endif // STRINGZILLA_PARALLEL_VIA_OPENMP
}

#pragma endregion Platform Pools

#pragma region Batch Verbs

/** What one worker's calls reported, at the start of its slot of the workspace. */
typedef struct sz_batch_words_t {
    sz_size_t overflow;
    sz_size_t malformed_index;
} sz_batch_words_t;

/** One tile of a batch: its strings and where its call writes. */
typedef struct sz_batch_tile_t {
    sz_strings_view_t strings;

    /** The index of the tile's first string in the batch. */
    sz_size_t first;

    /** Where a packed verb writes its rows, or null while the tile only sizes them. */
    void *rows;
    sz_size_t rows_capacity;

    /** Room for the tile's own boundaries, whose last one is the next tile's first. */
    sz_size_t *offsets;

    sz_batch_words_t words;
    void *workspace;
    sz_size_t workspace_bytes;
} sz_batch_tile_t;

/** One batch verb's arguments, each verb setting those it takes, under its own names. */
typedef struct sz_batch_task_t {
    sz_status_t (*call)(struct sz_batch_task_t const *task, sz_batch_tile_t *tile);
    void const *engine;
    sz_strings_view_t const *strings;
    sz_size_t threads;

    /** Tiles start at its multiples, 8 where a verb packs a bit per string so none share a byte. */
    sz_size_t granule;

    sz_size_t const *symbol_counts;
    sz_size_t bound;
    sz_f32_t radius;
    sz_size_t slots;
    sz_strings_view_t const *replacements;
    sz_size_t pattern_index;
    sz_f32_t const *document_lengths;
    sz_substrings_bm25_t const *parameters;
    sz_f32_t const *needle_weights;

    /** The output of a verb whose every string has a fixed place. */
    void *output;
    sz_size_t query_stride;
    sz_size_t string_stride;

    /** The rows of a packed verb, and the batch's boundaries, null for every other verb. */
    sz_ptr_t rows;
    sz_size_t row_bytes;
    sz_size_t rows_capacity;
    sz_size_t *offsets;

    void *workspace;
    sz_size_t slot_bytes;
    sz_size_t slot_strings;
} sz_batch_task_t;

/** Workers a batch of @p count strings runs on: one on a GPU, whose launch covers the batch. */
static sz_size_t sz_batch_threads_(sz_capability_t capability, sz_size_t count, sz_stream_or_threads_t stream) {
    // A CPU engine refuses a GPU stream only in the plain call
    if (capability > sz_cap_cpus_k || stream.handle) return 1;
    return sz_max_of_two(sz_min_of_two(stream.threads, count), 1);
}

/** Bytes ahead of the verb's workspace in a slot: its words, @p strings views and boundaries. */
static sz_size_t sz_batch_slot_header_(sz_size_t strings) {
    sz_size_t const per_string = sizeof(sz_string_view_t) + sizeof(sz_size_t);
    sz_size_t const bytes = sz_size_saturating_add(sz_size_saturating_mul(strings, per_string),
                                                   sizeof(sz_batch_words_t) + sizeof(sz_size_t));
    return sz_size_saturating_mul(sz_size_divide_round_up(bytes, sz_default_alignment_k), sz_default_alignment_k);
}

/** Strings in the largest tile of a batch of @p count, for one worker's slot. */
static sz_size_t sz_batch_largest_tile_(sz_size_t count, sz_size_t threads) {
    // A tile rounds both its ends down, so the coarsest granule adds under 8 strings
    return threads == 1 ? count : sz_min_of_two(count, sz_size_divide_round_up(count - count / 2, threads) + 8);
}

/** Grows @p workspace from one worker's, for its largest tile, to a slot for each of @p threads. */
static void sz_batch_workspace_grow_(sz_size_t count, sz_size_t threads, sz_workspace_t *workspace) {
    if (threads == 1) return;
    sz_size_t const header = sz_batch_slot_header_(sz_batch_largest_tile_(count, threads));
    sz_size_t *const sizes[2] = {&workspace->device.fastest_bytes, &workspace->device.smallest_bytes};
    for (int index = 0; index != 2; ++index) {
        sz_size_t const verb = sz_size_saturating_mul(sz_size_divide_round_up(*sizes[index], sz_default_alignment_k),
                                                      sz_default_alignment_k);
        *sizes[index] = sz_size_saturating_mul(sz_size_saturating_add(header, verb), threads);
    }
}

sz_status_t sz_parallel_levenshtein_distances_workspace(sz_levenshtein_engine_t const *engine,
                                                        sz_size_t candidates_count, sz_size_t candidates_bytes,
                                                        sz_workspace_t *workspace, sz_stream_or_threads_t stream) {
    sz_size_t const threads = sz_batch_threads_(engine->capability, candidates_count, stream);
    sz_status_t const status = sz_levenshtein_distances_workspace(
        engine, sz_batch_largest_tile_(candidates_count, threads), candidates_bytes, workspace, stream.handle);
    if (status == sz_success_k) sz_batch_workspace_grow_(candidates_count, threads, workspace);
    return status;
}

sz_status_t sz_parallel_ngrams_overlaps_workspace(sz_ngrams_engine_t const *engine, sz_size_t candidates_count,
                                                  sz_size_t candidates_bytes, sz_workspace_t *workspace,
                                                  sz_stream_or_threads_t stream) {
    sz_size_t const threads = sz_batch_threads_(engine->capability, candidates_count, stream);
    sz_status_t const status = sz_ngrams_overlaps_workspace(engine, sz_batch_largest_tile_(candidates_count, threads),
                                                            candidates_bytes, workspace, stream.handle);
    if (status == sz_success_k) sz_batch_workspace_grow_(candidates_count, threads, workspace);
    return status;
}

sz_status_t sz_parallel_ngrams_sketches_workspace(sz_ngrams_engine_t const *engine, sz_size_t texts_count,
                                                  sz_size_t texts_bytes, sz_size_t slots, sz_workspace_t *workspace,
                                                  sz_stream_or_threads_t stream) {
    sz_size_t const threads = sz_batch_threads_(engine->capability, texts_count, stream);
    sz_status_t const status = sz_ngrams_sketches_workspace(engine, sz_batch_largest_tile_(texts_count, threads),
                                                            texts_bytes, slots, workspace, stream.handle);
    if (status == sz_success_k) sz_batch_workspace_grow_(texts_count, threads, workspace);
    return status;
}

sz_status_t sz_parallel_substrings_workspace(sz_substrings_engine_t const *engine, sz_size_t haystacks_count,
                                             sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                             sz_stream_or_threads_t stream) {
    sz_size_t const threads = sz_batch_threads_(engine->capability, haystacks_count, stream);
    sz_status_t const status = sz_substrings_workspace(engine, sz_batch_largest_tile_(haystacks_count, threads),
                                                       haystacks_bytes, workspace, stream.handle);
    if (status == sz_success_k) sz_batch_workspace_grow_(haystacks_count, threads, workspace);
    return status;
}

sz_status_t sz_parallel_regex_workspace(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                        sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                        sz_stream_or_threads_t stream) {
    sz_size_t const threads = sz_batch_threads_(engine->capability, haystacks_count, stream);
    sz_status_t const status = sz_regex_workspace(engine, sz_batch_largest_tile_(haystacks_count, threads),
                                                  haystacks_bytes, workspace, stream.handle);
    if (status == sz_success_k) sz_batch_workspace_grow_(haystacks_count, threads, workspace);
    return status;
}

sz_status_t sz_parallel_subdocuments_workspace(sz_subdocuments_engine_t const *engine, sz_size_t documents_count,
                                               sz_size_t documents_bytes, sz_workspace_t *workspace,
                                               sz_stream_or_threads_t stream) {
    sz_size_t const threads = sz_batch_threads_(engine->capability, documents_count, stream);
    sz_status_t const status = sz_subdocuments_workspace(engine, sz_batch_largest_tile_(documents_count, threads),
                                                         documents_bytes, workspace, stream.handle);
    if (status == sz_success_k) sz_batch_workspace_grow_(documents_count, threads, workspace);
    return status;
}

/** Runs one tile's call, or nothing when the tile is empty or none of its rows fit. */
static sz_status_t sz_batch_tile_(sz_size_t tile_index, sz_size_t worker_index, void *context) {
    sz_batch_task_t const *task = (sz_batch_task_t const *)context;
    sz_size_t const count = task->strings->count;
    sz_size_t const first = sz_parallel_tile_start(tile_index, task->threads, count, task->granule);
    sz_size_t const end = sz_parallel_tile_start(tile_index + 1, task->threads, count, task->granule);
    if (first == end) return sz_success_k;

    sz_ptr_t const slot = (sz_ptr_t)task->workspace + worker_index * task->slot_bytes;
    sz_size_t const header = sz_batch_slot_header_(task->slot_strings);
    sz_batch_words_t *const words = (sz_batch_words_t *)slot;
    sz_string_view_t *const views = (sz_string_view_t *)(words + 1);
    sz_batch_tile_t tile = {0};
    tile.first = first;
    tile.offsets = (sz_size_t *)(views + task->slot_strings);
    tile.workspace = slot + header, tile.workspace_bytes = task->slot_bytes - header;
    if (task->rows) {
        sz_size_t const rows_first = task->offsets[first], rows_end = task->offsets[end];
        if (rows_first == rows_end || rows_first >= task->rows_capacity) return sz_success_k;
        tile.rows = task->rows + rows_first * task->row_bytes;
        tile.rows_capacity = sz_min_of_two(rows_end, task->rows_capacity) - rows_first;
    }
    sz_strings_slice(task->strings, first, 1, end - first, views, &tile.strings);

    sz_status_t const status = task->call(task, &tile);
    words->overflow += tile.words.overflow;
    // Later tiles still run, as an earlier one may yet find a document before this one
    if (status == sz_invalid_syntax_k) {
        words->malformed_index = sz_min_of_two(words->malformed_index, first + tile.words.malformed_index);
        return sz_success_k;
    }
    if (status == sz_success_k && task->offsets && !task->rows)
        for (sz_size_t index = 0; index != end - first; ++index)
            task->offsets[first + index + 1] = tile.offsets[index + 1] - tile.offsets[index];
    return status;
}

/** Runs @p task over every tile, returning the summed overflow and first malformed document. */
static sz_status_t sz_batch_pass_(sz_batch_task_t *task, sz_batch_words_t *words) {
    sz_ptr_t const slots = (sz_ptr_t)task->workspace;
    sz_batch_words_t const none = {0, STRINGZILLA_SIZE_MAX};
    for (sz_size_t worker = 0; worker != task->threads; ++worker)
        *(sz_batch_words_t *)(slots + worker * task->slot_bytes) = none;
    sz_status_t const status = sz_parallel_for_tiles(task->threads * sizeof(sz_size_t) * 8, task->threads,
                                                     sz_batch_tile_, task);
    *words = none;
    for (sz_size_t worker = 0; worker != task->threads; ++worker) {
        sz_batch_words_t const *own = (sz_batch_words_t const *)(slots + worker * task->slot_bytes);
        words->overflow = sz_size_saturating_add(words->overflow, own->overflow);
        words->malformed_index = sz_min_of_two(words->malformed_index, own->malformed_index);
    }
    if (status != sz_success_k) return status;
    return words->malformed_index == STRINGZILLA_SIZE_MAX ? sz_success_k : sz_invalid_syntax_k;
}

/** Runs a batch on more than one thread. A packed verb runs twice, to size its rows and to fill
 *  them, as a tile's first row follows from every tile before it. */
static sz_status_t sz_batch_run_(sz_batch_task_t *task, sz_size_t *malformed_index, sz_size_t *overflow,
                                 void *workspace, sz_size_t workspace_bytes) {
    sz_size_t const count = task->strings->count;
    sz_ptr_t const rows = task->rows;
    sz_batch_words_t words;
    task->rows = STRINGZILLA_NULL;
    if (!task->granule) task->granule = 1;
    task->workspace = workspace;
    task->slot_bytes = workspace_bytes / task->threads / sz_default_alignment_k * sz_default_alignment_k;
    task->slot_strings = sz_batch_largest_tile_(count, task->threads);
    if (!workspace || task->slot_bytes < sz_batch_slot_header_(task->slot_strings)) return sz_unexpected_dimensions_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;

    sz_status_t status = sz_batch_pass_(task, &words);
    if (status == sz_success_k && task->offsets) {
        task->offsets[0] = 0;
        for (sz_size_t index = 0; index != count; ++index) task->offsets[index + 1] += task->offsets[index];
        if (rows && task->rows_capacity) {
            // The fill skips tiles without rows, so the sizing pass keeps the overflow count
            sz_batch_words_t filled;
            task->rows = rows;
            status = sz_batch_pass_(task, &filled);
        }
    }
    if (overflow) *overflow = words.overflow;
    if (malformed_index) *malformed_index = sz_min_of_two(words.malformed_index, count);
    return status;
}

/** Turns the haystack indices of a tile's written matches into the batch's. */
static void sz_batch_shift_matches_(sz_batch_tile_t const *tile) {
    sz_match_t *const matches = (sz_match_t *)tile->rows;
    sz_size_t const written = sz_min_of_two(tile->rows_capacity, tile->offsets[tile->strings.count]);
    for (sz_size_t index = 0; index != written; ++index) matches[index].haystack_index += tile->first;
}

static sz_status_t sz_levenshtein_distances_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_levenshtein_distances((sz_levenshtein_engine_t const *)task->engine, &tile->strings,
                                    task->symbol_counts ? task->symbol_counts + tile->first : STRINGZILLA_NULL,
                                    STRINGZILLA_NULL, task->bound,
                                    (sz_size_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                                    task->query_stride, tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_levenshtein_distances(sz_levenshtein_engine_t const *engine,
                                              sz_strings_view_t const *candidates, sz_size_t const *symbol_counts,
                                              sz_size_t const *order, sz_size_t bound, sz_size_t *distances,
                                              sz_size_t distances_stride, void *workspace, sz_size_t workspace_bytes,
                                              sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, candidates->count, stream);
    if (task.threads == 1)
        return sz_levenshtein_distances(engine, candidates, symbol_counts, order, bound, distances, distances_stride,
                                        workspace, workspace_bytes, stream.handle);
    // A tile checks the stride against its own candidates alone
    if (distances_stride / sizeof(sz_size_t) < candidates->count) return sz_unexpected_dimensions_k;
    task.call = sz_levenshtein_distances_tile_, task.engine = engine, task.strings = candidates;
    task.symbol_counts = symbol_counts, task.bound = bound;
    task.output = distances, task.query_stride = distances_stride, task.string_stride = sizeof(sz_size_t);
    return sz_batch_run_(&task, STRINGZILLA_NULL, STRINGZILLA_NULL, workspace, workspace_bytes);
}

static sz_status_t sz_ngrams_overlaps_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_ngrams_overlaps((sz_ngrams_engine_t const *)task->engine, &tile->strings, task->radius,
                              (sz_f32_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                              task->query_stride, task->string_stride, tile->workspace, tile->workspace_bytes,
                              STRINGZILLA_NULL);
}

sz_status_t sz_parallel_ngrams_overlaps(sz_ngrams_engine_t const *engine, sz_strings_view_t const *candidates,
                                        sz_f32_t radius, sz_f32_t *shares, sz_size_t shares_query_stride,
                                        sz_size_t shares_candidate_stride, void *workspace, sz_size_t workspace_bytes,
                                        sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, candidates->count, stream);
    if (task.threads == 1)
        return sz_ngrams_overlaps(engine, candidates, radius, shares, shares_query_stride, shares_candidate_stride,
                                  workspace, workspace_bytes, stream.handle);
    // A tile checks the stride against its own candidates alone
    if (shares_query_stride < sz_size_saturating_mul(candidates->count, shares_candidate_stride))
        return sz_unexpected_dimensions_k;
    task.call = sz_ngrams_overlaps_tile_, task.engine = engine, task.strings = candidates;
    task.radius = radius, task.output = shares;
    task.query_stride = shares_query_stride, task.string_stride = shares_candidate_stride;
    return sz_batch_run_(&task, STRINGZILLA_NULL, STRINGZILLA_NULL, workspace, workspace_bytes);
}

static sz_status_t sz_ngrams_sketches_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_ngrams_sketches((sz_ngrams_engine_t const *)task->engine, &tile->strings, task->slots,
                              (sz_u8_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                              task->string_stride, tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_ngrams_sketches(sz_ngrams_engine_t const *engine, sz_strings_view_t const *texts,
                                        sz_size_t slots, sz_u8_t *sketches, sz_size_t sketches_stride, void *workspace,
                                        sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, texts->count, stream);
    if (task.threads == 1)
        return sz_ngrams_sketches(engine, texts, slots, sketches, sketches_stride, workspace, workspace_bytes,
                                  stream.handle);
    task.call = sz_ngrams_sketches_tile_, task.engine = engine, task.strings = texts;
    task.slots = slots, task.output = sketches, task.string_stride = sketches_stride;
    return sz_batch_run_(&task, STRINGZILLA_NULL, STRINGZILLA_NULL, workspace, workspace_bytes);
}

static sz_status_t sz_substrings_contains_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_substrings_contains((sz_substrings_engine_t const *)task->engine, &tile->strings,
                                  (sz_u1x8_t *)task->output + tile->first / 8, tile->workspace, tile->workspace_bytes,
                                  STRINGZILLA_NULL);
}

sz_status_t sz_parallel_substrings_contains(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_u1x8_t *contained, void *workspace, sz_size_t workspace_bytes,
                                            sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_substrings_contains(engine, haystacks, contained, workspace, workspace_bytes, stream.handle);
    task.call = sz_substrings_contains_tile_, task.engine = engine, task.strings = haystacks;
    task.output = contained, task.granule = 8;
    return sz_batch_run_(&task, STRINGZILLA_NULL, STRINGZILLA_NULL, workspace, workspace_bytes);
}

static sz_status_t sz_substrings_counts_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_substrings_counts((sz_substrings_engine_t const *)task->engine, &tile->strings,
                                (sz_size_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                                task->string_stride, &tile->words.overflow, tile->workspace, tile->workspace_bytes,
                                STRINGZILLA_NULL);
}

sz_status_t sz_parallel_substrings_counts(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                          sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                          void *workspace, sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_substrings_counts(engine, haystacks, counts, counts_stride, overflow, workspace, workspace_bytes,
                                    stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_substrings_counts_tile_, task.engine = engine, task.strings = haystacks;
    task.output = counts, task.string_stride = counts_stride;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_substrings_search_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    sz_status_t const status = sz_substrings_search(
        (sz_substrings_engine_t const *)task->engine, &tile->strings, (sz_match_t *)tile->rows, tile->rows_capacity,
        tile->offsets, &tile->words.overflow, tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
    if (status == sz_success_k) sz_batch_shift_matches_(tile);
    return status;
}

sz_status_t sz_parallel_substrings_search(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                          sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                          sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                          sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_substrings_search(engine, haystacks, matches, matches_capacity, matches_offsets, overflow, workspace,
                                    workspace_bytes, stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_substrings_search_tile_, task.engine = engine, task.strings = haystacks;
    task.rows = (sz_ptr_t)matches, task.row_bytes = sizeof(sz_match_t), task.rows_capacity = matches_capacity,
    task.offsets = matches_offsets;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_substrings_replace_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_substrings_replace((sz_substrings_engine_t const *)task->engine, &tile->strings, task->replacements,
                                 (sz_ptr_t)tile->rows, tile->rows_capacity, tile->offsets, &tile->words.overflow,
                                 tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_substrings_replace(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                           sz_strings_view_t const *replacements, sz_ptr_t target,
                                           sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                           void *workspace, sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_substrings_replace(engine, haystacks, replacements, target, target_capacity, offsets, overflow,
                                     workspace, workspace_bytes, stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_substrings_replace_tile_, task.engine = engine, task.strings = haystacks;
    task.replacements = replacements;
    task.rows = (sz_ptr_t)target, task.row_bytes = sizeof(char), task.rows_capacity = target_capacity,
    task.offsets = offsets;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_substrings_bm25_scores_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_substrings_bm25_scores((sz_substrings_engine_t const *)task->engine, &tile->strings,
                                     task->document_lengths ? task->document_lengths + tile->first : STRINGZILLA_NULL,
                                     task->parameters, task->needle_weights,
                                     (sz_f32_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                                     task->string_stride, tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_substrings_bm25_scores(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                               sz_f32_t const *document_lengths, sz_substrings_bm25_t const *parameters,
                                               sz_f32_t const *needle_weights, sz_f32_t *scores,
                                               sz_size_t scores_stride, void *workspace, sz_size_t workspace_bytes,
                                               sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_substrings_bm25_scores(engine, haystacks, document_lengths, parameters, needle_weights, scores,
                                         scores_stride, workspace, workspace_bytes, stream.handle);
    task.call = sz_substrings_bm25_scores_tile_, task.engine = engine, task.strings = haystacks;
    task.document_lengths = document_lengths, task.parameters = parameters, task.needle_weights = needle_weights;
    task.output = scores, task.string_stride = scores_stride;
    return sz_batch_run_(&task, STRINGZILLA_NULL, STRINGZILLA_NULL, workspace, workspace_bytes);
}

static sz_status_t sz_regex_contains_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_regex_contains((sz_regex_engine_t const *)task->engine, &tile->strings,
                             (sz_u1x8_t *)task->output + tile->first / 8, &tile->words.overflow, tile->workspace,
                             tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_regex_contains(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                       sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                       sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_regex_contains(engine, haystacks, contained, overflow, workspace, workspace_bytes, stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_regex_contains_tile_, task.engine = engine, task.strings = haystacks;
    task.output = contained, task.granule = 8;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_regex_counts_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_regex_counts((sz_regex_engine_t const *)task->engine, &tile->strings,
                           (sz_size_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                           task->string_stride, &tile->words.overflow, tile->workspace, tile->workspace_bytes,
                           STRINGZILLA_NULL);
}

sz_status_t sz_parallel_regex_counts(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                     sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                     sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_regex_counts(engine, haystacks, counts, counts_stride, overflow, workspace, workspace_bytes,
                               stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_regex_counts_tile_, task.engine = engine, task.strings = haystacks;
    task.output = counts, task.string_stride = counts_stride;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_regex_search_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    sz_status_t const status = sz_regex_search(
        (sz_regex_engine_t const *)task->engine, &tile->strings, (sz_match_t *)tile->rows, tile->rows_capacity,
        tile->offsets, &tile->words.overflow, tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
    if (status == sz_success_k) sz_batch_shift_matches_(tile);
    return status;
}

sz_status_t sz_parallel_regex_search(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                     sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                     sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_regex_search(engine, haystacks, matches, matches_capacity, matches_offsets, overflow, workspace,
                               workspace_bytes, stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_regex_search_tile_, task.engine = engine, task.strings = haystacks;
    task.rows = (sz_ptr_t)matches, task.row_bytes = sizeof(sz_match_t), task.rows_capacity = matches_capacity,
    task.offsets = matches_offsets;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_regex_replace_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_regex_replace((sz_regex_engine_t const *)task->engine, &tile->strings, task->replacements,
                            (sz_ptr_t)tile->rows, tile->rows_capacity, tile->offsets, &tile->words.overflow,
                            tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_regex_replace(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                      sz_strings_view_t const *replacements, sz_ptr_t target, sz_size_t target_capacity,
                                      sz_size_t *offsets, sz_size_t *overflow, void *workspace,
                                      sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_regex_replace(engine, haystacks, replacements, target, target_capacity, offsets, overflow, workspace,
                                workspace_bytes, stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_regex_replace_tile_, task.engine = engine, task.strings = haystacks;
    task.replacements = replacements;
    task.rows = (sz_ptr_t)target, task.row_bytes = sizeof(char), task.rows_capacity = target_capacity,
    task.offsets = offsets;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_regex_extract_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    sz_status_t const status = sz_regex_extract((sz_regex_engine_t const *)task->engine, &tile->strings,
                                                task->pattern_index, (sz_match_t *)tile->rows, tile->rows_capacity,
                                                tile->offsets, &tile->words.overflow, tile->workspace,
                                                tile->workspace_bytes, STRINGZILLA_NULL);
    if (status == sz_success_k) sz_batch_shift_matches_(tile);
    return status;
}

sz_status_t sz_parallel_regex_extract(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                      sz_size_t pattern_index, sz_match_t *groups, sz_size_t groups_capacity,
                                      sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                      sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, haystacks->count, stream);
    if (task.threads == 1)
        return sz_regex_extract(engine, haystacks, pattern_index, groups, groups_capacity, groups_offsets, overflow,
                                workspace, workspace_bytes, stream.handle);
    if (!overflow) return sz_unexpected_dimensions_k;
    task.call = sz_regex_extract_tile_, task.engine = engine, task.strings = haystacks;
    task.pattern_index = pattern_index;
    task.rows = (sz_ptr_t)groups, task.row_bytes = sizeof(sz_match_t), task.rows_capacity = groups_capacity,
    task.offsets = groups_offsets;
    return sz_batch_run_(&task, STRINGZILLA_NULL, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_subdocuments_contains_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_subdocuments_contains((sz_subdocuments_engine_t const *)task->engine, &tile->strings,
                                    (sz_u1x8_t *)task->output + tile->first / 8, &tile->words.malformed_index,
                                    &tile->words.overflow, tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_subdocuments_contains(sz_subdocuments_engine_t const *engine,
                                              sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                              sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                              sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, documents->count, stream);
    if (task.threads == 1)
        return sz_subdocuments_contains(engine, documents, contained, malformed_index, overflow, workspace,
                                        workspace_bytes, stream.handle);
    if (!malformed_index || !overflow) return sz_unexpected_dimensions_k;
    task.call = sz_subdocuments_contains_tile_, task.engine = engine, task.strings = documents;
    task.output = contained, task.granule = 8;
    return sz_batch_run_(&task, malformed_index, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_subdocuments_counts_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    return sz_subdocuments_counts((sz_subdocuments_engine_t const *)task->engine, &tile->strings,
                                  (sz_size_t *)sz_advance_bytes_(task->output, tile->first * task->string_stride),
                                  task->string_stride, &tile->words.malformed_index, &tile->words.overflow,
                                  tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
}

sz_status_t sz_parallel_subdocuments_counts(sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents,
                                            sz_size_t *counts, sz_size_t counts_stride, sz_size_t *malformed_index,
                                            sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                            sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, documents->count, stream);
    if (task.threads == 1)
        return sz_subdocuments_counts(engine, documents, counts, counts_stride, malformed_index, overflow, workspace,
                                      workspace_bytes, stream.handle);
    if (!malformed_index || !overflow) return sz_unexpected_dimensions_k;
    task.call = sz_subdocuments_counts_tile_, task.engine = engine, task.strings = documents;
    task.output = counts, task.string_stride = counts_stride;
    return sz_batch_run_(&task, malformed_index, overflow, workspace, workspace_bytes);
}

static sz_status_t sz_subdocuments_search_tile_(sz_batch_task_t const *task, sz_batch_tile_t *tile) {
    sz_status_t const status = sz_subdocuments_search((sz_subdocuments_engine_t const *)task->engine, &tile->strings,
                                                      (sz_match_t *)tile->rows, tile->rows_capacity, tile->offsets,
                                                      &tile->words.malformed_index, &tile->words.overflow,
                                                      tile->workspace, tile->workspace_bytes, STRINGZILLA_NULL);
    if (status == sz_success_k) sz_batch_shift_matches_(tile);
    return status;
}

sz_status_t sz_parallel_subdocuments_search(sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents,
                                            sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                            sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                            sz_size_t workspace_bytes, sz_stream_or_threads_t stream) {
    sz_batch_task_t task = {0};
    task.threads = sz_batch_threads_(engine->capability, documents->count, stream);
    if (task.threads == 1)
        return sz_subdocuments_search(engine, documents, matches, matches_capacity, matches_offsets, malformed_index,
                                      overflow, workspace, workspace_bytes, stream.handle);
    if (!malformed_index || !overflow) return sz_unexpected_dimensions_k;
    task.call = sz_subdocuments_search_tile_, task.engine = engine, task.strings = documents;
    task.rows = (sz_ptr_t)matches, task.row_bytes = sizeof(sz_match_t), task.rows_capacity = matches_capacity,
    task.offsets = matches_offsets;
    return sz_batch_run_(&task, malformed_index, overflow, workspace, workspace_bytes);
}

#pragma endregion Batch Verbs
