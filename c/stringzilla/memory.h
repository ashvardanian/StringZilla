/**
 *  @file c/stringzilla/memory.h
 *  @author Ash Vardanian
 *  @date December 19, 2026
 *  @brief Where the blocks of the verbs come from and how bytes move between the host and a device.
 *
 *  - @c sz_allocator_init_unified_best - an allocator of blocks the host and a device share.
 *  - @c sz_allocator_init_device_best - an allocator of blocks only the device reads and writes.
 *  - @c sz_allocator_init_pinned_best - an allocator of host pages the device reads over the bus.
 *  - @c sz_memory_copy_best - a copy queued on a stream, between any two of those blocks.
 *
 *  On the CPU every allocator hands out the heap and a copy is a plain one, so code written for a
 *  GPU runs unchanged on a CPU mask with a null stream.
 *
 *  On Metal a block is known only to the library whose allocator made it, so a buffer read by
 *  StringZilla verbs comes from a StringZilla allocator.
 */
#ifndef STRINGZILLA_MEMORY_H_
#define STRINGZILLA_MEMORY_H_

#include "stringzilla/types.h"        // `sz_allocator_t`, `sz_stream_t`
#include "stringzilla/capabilities.h" // `sz_capability_t`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Memory Management

/**
 *  @brief Initializes an allocator whose blocks both the host and the device of @p capabilities
 *      address: the host heap on the CPU, managed memory on CUDA and ROCm, shared buffers on Metal.
 *
 *  Each call allocates on the device of the stream it is given, so one allocator serves every
 *  device of its vendor.
 *
 *  Pinned and unified blocks are host-visible and may be allocated and freed with a null stream,
 *  from the CPU: on the current device for CUDA and ROCm, on the system default one for Metal.
 *  Device blocks need their device stream to allocate, and any block frees with a null stream.
 *
 *  On CUDA and ROCm a free that names a stream of the block's device covers only the work queued
 *  there, so join every other stream using the block first, while a null stream, or one elsewhere
 *  after its own work, waits for everything the block's device runs. A device block goes behind a
 *  stream of its own device without waiting. Pinned and unified ones wait for at least the stream
 *  they name, and the driver may make them wait for the whole device, as CUDA's does.
 *
 *  While a graph is captured, a device may refuse to wait, which keeps a device block freed without
 *  a stream of its device, and the driver may refuse to free any block but a device one behind its
 *  stream. On CUDA a refused wait voids even a relaxed capture, so freeing a pinned or unified
 *  block with a null stream does too. Nobody is told, so free device blocks with their stream.
 *
 *  @param[out] allocator The allocator to initialize, left alone on failure.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cuda reports;
 *      its group picks the CPU or a GPU vendor.
 *
 *  @par Statuses:
 *  - @c sz_missing_gpu_k A GPU vendor this library was built without.
 */
STRINGZILLA_API sz_status_t sz_allocator_init_unified_best(sz_allocator_t *allocator, sz_capability_t capabilities);

/** Initializes an allocator of device memory on CUDA and ROCm, shared buffers on Metal, or the heap
 *  on the CPU. On CUDA and ROCm a block starts and ends in the order of the stream it names, so
 *  other streams wait for that one before touching it. */
STRINGZILLA_API sz_status_t sz_allocator_init_device_best(sz_allocator_t *allocator, sz_capability_t capabilities);

/** Initializes an allocator of page-locked host memory on CUDA and ROCm, shared buffers on Metal,
 *  or the heap on the CPU. */
STRINGZILLA_API sz_status_t sz_allocator_init_pinned_best(sz_allocator_t *allocator, sz_capability_t capabilities);

/** @copydoc sz_allocator_init_unified_best */
STRINGZILLA_API sz_status_t sz_allocator_init_unified_cuda(sz_allocator_t *allocator);
/** @copydoc sz_allocator_init_device_best */
STRINGZILLA_API sz_status_t sz_allocator_init_device_cuda(sz_allocator_t *allocator);
/** @copydoc sz_allocator_init_pinned_best */
STRINGZILLA_API sz_status_t sz_allocator_init_pinned_cuda(sz_allocator_t *allocator);

/** @copydoc sz_allocator_init_unified_best */
STRINGZILLA_API sz_status_t sz_allocator_init_unified_rocm(sz_allocator_t *allocator);
/** @copydoc sz_allocator_init_device_best */
STRINGZILLA_API sz_status_t sz_allocator_init_device_rocm(sz_allocator_t *allocator);
/** @copydoc sz_allocator_init_pinned_best */
STRINGZILLA_API sz_status_t sz_allocator_init_pinned_rocm(sz_allocator_t *allocator);

/** @copydoc sz_allocator_init_unified_best */
STRINGZILLA_API sz_status_t sz_allocator_init_unified_metal(sz_allocator_t *allocator);
/** @copydoc sz_allocator_init_device_best */
STRINGZILLA_API sz_status_t sz_allocator_init_device_metal(sz_allocator_t *allocator);
/** @copydoc sz_allocator_init_pinned_best */
STRINGZILLA_API sz_status_t sz_allocator_init_pinned_metal(sz_allocator_t *allocator);

#pragma endregion Memory Management

#pragma region Transfers

/**
 *  @brief Queues a copy of @p bytes from @p source to @p target behind the work on @p stream.
 *  @param[out] target The block to write, which may not overlap @p source.
 *  @param[in] source The block to read.
 *  @param[in] bytes The size of both blocks, where zero copies nothing.
 *  @param[in] capabilities One device's capabilities, whose group picks the runtime that copies.
 *  @param[in] stream Null on the CPU, or a stream of that vendor, never null.
 *
 *  The CPU copies at once. A copy between pinned and device blocks returns without waiting, and
 *  both stay allocated, @p source unchanged and @p target unread on the host, until @p stream is
 *  synchronized. Pageable host memory costs a wait on every vendor: on CUDA and ROCm a copy from it
 *  returns once the source is staged and one into it once it completes, while Metal waits for
 *  @p stream, as it does for a block this library's allocators did not make.
 *
 *  @par Statuses:
 *  - @c sz_device_memory_mismatch_k A CPU copy given a stream, or a range the runtime refuses.
 *  - @c sz_device_code_mismatch_k A copy the runtime fails to queue.
 *  - @c sz_missing_gpu_k A null stream on a GPU, or a vendor missing from this build.
 */
STRINGZILLA_API sz_status_t sz_memory_copy_best(void *target, void const *source, sz_size_t bytes,
                                                sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_memory_copy_best */
STRINGZILLA_API sz_status_t sz_memory_copy_serial(void *target, void const *source, sz_size_t bytes,
                                                  sz_stream_t stream);

/** @copydoc sz_memory_copy_best */
STRINGZILLA_API sz_status_t sz_memory_copy_cuda(void *target, void const *source, sz_size_t bytes, sz_stream_t stream);

/** @copydoc sz_memory_copy_best */
STRINGZILLA_API sz_status_t sz_memory_copy_rocm(void *target, void const *source, sz_size_t bytes, sz_stream_t stream);

/** @copydoc sz_memory_copy_best */
STRINGZILLA_API sz_status_t sz_memory_copy_metal(void *target, void const *source, sz_size_t bytes, sz_stream_t stream);

#pragma endregion Transfers

#pragma region Tapes

/** The allocator a tape uses: @p allocator when given, the heap for CPU @p capabilities, or else
 *  device memory of the GPU they name. */
STRINGZILLA_INLINE sz_status_t sz_allocator_init_for_tape_(sz_allocator_t *chosen, sz_allocator_t const *allocator,
                                                           sz_capability_t capabilities) {
    if (allocator) {
        *chosen = *allocator;
        return sz_success_k;
    }
    if (!(capabilities & sz_cap_gpus_k)) return sz_allocator_init_heap(chosen);
    return sz_allocator_init_device_best(chosen, capabilities);
}

/**
 *  @brief Gives @p span blocks for @p count strings of @p payload_bytes together, with 32-bit
 *      offsets while the payload fits them, for @c sz_strings_span_free to release.
 *  @param[out] span Overwritten with the new blocks, never freeing older ones.
 *  @param[in] count The strings the offsets block fits.
 *  @param[in] payload_bytes The bytes the payload block fits.
 *  @param[in] allocator Where both blocks come from, or null for the heap with CPU @p capabilities
 *      and device memory of the GPU they name otherwise.
 *  @param[in] capabilities The device a null @p allocator serves, as the dispatched verbs take it.
 *  @param[in] stream Null on the CPU, or the GPU stream whose device the blocks serve.
 *
 *  @par Statuses:
 *  - @c sz_overflow_risk_k An offsets block no size can hold, before anything is allocated.
 *  - @c sz_bad_alloc_k A refused block, leaving @p span empty and nothing allocated.
 *  - @c sz_missing_gpu_k A null @p allocator with GPU @p capabilities of a vendor this build lacks.
 *  - @c sz_missing_library_k A null @p allocator with GPU @p capabilities in a header-only build.
 */
STRINGZILLA_INLINE sz_status_t sz_strings_span_allocate(sz_strings_span_t *span, sz_size_t count,
                                                        sz_size_t payload_bytes, sz_allocator_t *allocator,
                                                        sz_capability_t capabilities, sz_stream_t stream) {
    sz_strings_layout_t const layout = payload_bytes >= 0xFFFFFFFFu ? sz_strings_u64_tape_k : sz_strings_u32_tape_k;
    sz_size_t const offsets_bytes = sz_strings_offsets_bytes_(layout, count);
    sz_allocator_t blocks;
    span->layout = sz_strings_u32_tape_k, span->count = 0, span->payload_bytes = 0;
    span->data.u32_tape.data = STRINGZILLA_NULL, span->data.u32_tape.offsets = STRINGZILLA_NULL;
    if (offsets_bytes == STRINGZILLA_SIZE_MAX) return sz_overflow_risk_k;
    sz_status_t const chosen = sz_allocator_init_for_tape_(&blocks, allocator, capabilities);
    if (chosen != sz_success_k) return chosen;
    void *const offsets = blocks.allocate(offsets_bytes, blocks.handle, stream);
    sz_ptr_t const payload = offsets && payload_bytes ? (sz_ptr_t)blocks.allocate(payload_bytes, blocks.handle, stream)
                                                      : STRINGZILLA_NULL;
    if (!offsets || (payload_bytes && !payload)) {
        if (offsets) blocks.free(offsets, offsets_bytes, blocks.handle, stream);
        return sz_bad_alloc_k;
    }
    span->layout = layout, span->count = count, span->payload_bytes = payload_bytes;
    if (layout == sz_strings_u64_tape_k)
        span->data.u64_tape.data = payload, span->data.u64_tape.offsets = (sz_u64_t *)offsets;
    else span->data.u32_tape.data = payload, span->data.u32_tape.offsets = (sz_u32_t *)offsets;
    return sz_success_k;
}

/**
 *  @brief Returns both blocks of @p span and leaves it empty.
 *  @param[in,out] span A tape @c sz_strings_span_allocate filled.
 *  @param[in] allocator The allocator the blocks came from, or null for the one a null allocator
 *      chose at @c sz_strings_span_allocate from the same @p capabilities.
 *  @param[in] capabilities The device a null @p allocator serves, as at allocation.
 *  @param[in] stream Null on the CPU, or a GPU stream of the device the blocks serve.
 *
 *  A device tape freed with a null allocator and CPU @p capabilities goes to the heap, which never
 *  allocated it, so the free is undefined: pass the allocator, or the capabilities it was allocated
 *  with. When no allocator can be chosen, nothing is freed and @p span is left as it was.
 */
STRINGZILLA_INLINE void sz_strings_span_free(sz_strings_span_t *span, sz_allocator_t *allocator,
                                             sz_capability_t capabilities, sz_stream_t stream) {
    sz_allocator_t blocks;
    void *const offsets = sz_strings_offsets_block_(span);
    if (!offsets || sz_allocator_init_for_tape_(&blocks, allocator, capabilities) != sz_success_k) return;
    sz_ptr_t const payload = sz_strings_payload_(span);
    if (payload) blocks.free(payload, span->payload_bytes, blocks.handle, stream);
    blocks.free(offsets, sz_strings_offsets_bytes_(span->layout, span->count), blocks.handle, stream);
    span->layout = sz_strings_u32_tape_k, span->count = 0, span->payload_bytes = 0;
    span->data.u32_tape.data = STRINGZILLA_NULL, span->data.u32_tape.offsets = STRINGZILLA_NULL;
}

#pragma endregion Tapes

#ifdef __cplusplus
}
#endif // __cplusplus

/*  Header-only builds link no library, so their dispatch points only report it missing. */
#if STRINGZILLA_HEADER_ONLY
#include "stringzilla/cuda.cuh" // `sz_free_device_cuda_`
#include "stringzilla/rocm.cuh" // `sz_free_device_rocm_`

#ifdef __cplusplus
extern "C" {
#endif

/*  An engine's device copy is the one block a header-only build frees through no allocator, so the
 *  one vendor it compiles for releases it, on the device that owns it. */
#if STRINGZILLA_ARCH_CUDA_
STRINGZILLA_INLINE void sz_engine_release_device_(void *memory_device, sz_size_t memory_bytes,
                                                  sz_capability_t capability, sz_stream_t stream) {
    if (!memory_device || sz_capability_group_of_(capability) != sz_capability_group_cuda_k) return;
    sz_free_device_cuda_(memory_device, memory_bytes, STRINGZILLA_NULL, stream);
}
#endif
#if STRINGZILLA_ARCH_ROCM_
STRINGZILLA_INLINE void sz_engine_release_device_(void *memory_device, sz_size_t memory_bytes,
                                                  sz_capability_t capability, sz_stream_t stream) {
    if (!memory_device || sz_capability_group_of_(capability) != sz_capability_group_rocm_k) return;
    sz_free_device_rocm_(memory_device, memory_bytes, STRINGZILLA_NULL, stream);
}
#endif
#if !STRINGZILLA_ARCH_CUDA_ && !STRINGZILLA_ARCH_ROCM_
STRINGZILLA_INLINE void sz_engine_release_device_(void *memory_device, sz_size_t memory_bytes,
                                                  sz_capability_t capability, sz_stream_t stream) {
    sz_unused_(memory_device), sz_unused_(memory_bytes), sz_unused_(capability), sz_unused_(stream);
}
#endif

STRINGZILLA_API sz_status_t sz_allocator_init_unified_best(sz_allocator_t *allocator, sz_capability_t capabilities) {
    sz_unused_(allocator), sz_unused_(capabilities);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_best(sz_allocator_t *allocator, sz_capability_t capabilities) {
    sz_unused_(allocator), sz_unused_(capabilities);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_best(sz_allocator_t *allocator, sz_capability_t capabilities) {
    sz_unused_(allocator), sz_unused_(capabilities);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_unified_cuda(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_cuda(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_cuda(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_unified_rocm(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_rocm(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_rocm(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_unified_metal(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_metal(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_metal(sz_allocator_t *allocator) {
    sz_unused_(allocator);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_memory_copy_best(void *target, void const *source, sz_size_t bytes,
                                                sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(target), sz_unused_(source), sz_unused_(bytes), sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_memory_copy_serial(void *target, void const *source, sz_size_t bytes,
                                                  sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (bytes) memcpy(target, source, bytes);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_memory_copy_cuda(void *target, void const *source, sz_size_t bytes, sz_stream_t stream) {
    sz_unused_(target), sz_unused_(source), sz_unused_(bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_memory_copy_rocm(void *target, void const *source, sz_size_t bytes, sz_stream_t stream) {
    sz_unused_(target), sz_unused_(source), sz_unused_(bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_memory_copy_metal(void *target, void const *source, sz_size_t bytes,
                                                 sz_stream_t stream) {
    sz_unused_(target), sz_unused_(source), sz_unused_(bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

#ifdef __cplusplus
}
#endif // __cplusplus
#endif // STRINGZILLA_HEADER_ONLY

#endif // STRINGZILLA_MEMORY_H_
