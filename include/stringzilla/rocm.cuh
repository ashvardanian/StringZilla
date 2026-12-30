/**
 *  @file include/stringzilla/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief The HIP runtime as the library's ROCm host code drives it: the device scope an engine
 *      call runs in, the memory both sides address, the launches, the streams and the producers,
 *      and the cross-lane steps its kernels hand the shared walks.
 *
 *  Every call runs on the device of the stream record it is given, which @c sz_device_enter_rocm_
 *  makes current for its duration; a null stream names the CPU, so a ROCm call refuses it.
 *
 *  Only hipcc sees past the guard, and nothing here is shared with CUDA, whose twins live in
 *  <tt>cuda.cuh</tt> under their own names. AMD has no clusters and no block stealing, so neither appears
 *  here, and a family's ROCm host code launches every grid flat.
 *
 *  @sa include/stringzilla/cuda.cuh
 *  @sa include/stringzilla/types.cuh
 */
#ifndef STRINGZILLA_ROCM_CUH_
#define STRINGZILLA_ROCM_CUH_

#include "stringzilla/types.cuh"        // `sz_u32_popcount_simt_`
#include "stringzilla/capabilities.h"   // `sz_cap_rocm_k`, `sz_cap_cdna3_k`, `sz_cap_cdna4_k`, `sz_cap_cdna5_k`
#include "stringzilla/compare/serial.h" // `sz_equal_serial_`

#if STRINGZILLA_ARCH_ROCM_
#include <hip/hip_runtime.h> // `hipLaunchKernel`, `hipMallocManaged`, `hipSetDevice`

#if (STRINGZILLA_HEADER_ONLY || STRINGZILLA_TARGET_ROCM) && \
    (STRINGZILLA_FAMILY_UTF8_NORMALIZE || STRINGZILLA_FAMILY_STRINGS)
#include "stringzilla/utf8_normalize/simt.cuh" // `sz_utf8_normalize_tables_place_simt_`
#endif

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Device Memory

/** A stream this library made or adopted. Freeing it destroys @c owned_queue, null for an adopted
 *  queue, and the normalization tables @c utf8_normalize_tables uploaded. */
typedef struct sz_stream_rocm_t_ {
    hipStream_t queue;
    int device;
    hipStream_t owned_queue;
    void *utf8_normalize_tables;
} sz_stream_rocm_t_;

/** The @c hipStream_t of a stream record. */
STRINGZILLA_INLINE hipStream_t sz_stream_queue_rocm_(sz_stream_t stream) {
    return ((sz_stream_rocm_t_ const *)stream)->queue;
}

/**
 *  @brief Makes the device of the record @p stream current for one call, keeping the caller's
 *      device in @p caller.
 *  @param[in] stream A @c sz_stream_init_rocm or @c sz_stream_adopt_rocm record naming its device.
 *  @return @c sz_success_k, or @c sz_missing_gpu_k for a null stream or a device the runtime
 *      cannot make current, which leaves the caller's device current.
 */
STRINGZILLA_INLINE sz_status_t sz_device_enter_rocm_(sz_stream_t stream, int *caller) {
    if (!stream) return sz_missing_gpu_k;
    sz_stream_rocm_t_ const *const record = (sz_stream_rocm_t_ const *)stream;
    if (hipGetDevice(caller) != hipSuccess) return sz_missing_gpu_k;
    return hipSetDevice(record->device) == hipSuccess ? sz_success_k : sz_missing_gpu_k;
}

/** Makes @p caller current again, closing the scope @c sz_device_enter_rocm_ opened. */
STRINGZILLA_INLINE void sz_device_leave_rocm_(int caller) { sz_unused_(hipSetDevice(caller)); }

/** Whether @p address lies in a virtual-memory range another device owns that @p device may read
 *  and write, as @c hipMemSetAccess grants for peer views. */
STRINGZILLA_INLINE sz_bool_t sz_mapped_read_write_rocm_(void const *address, int device) {
    unsigned long long flags = 0;
    hipMemLocation location;
    location.type = hipMemLocationTypeDevice, location.id = device;
    return (sz_bool_t)(hipMemGetAccess(&flags, &location, (void *)address) == hipSuccess &&
                       flags == hipMemAccessFlagsProtReadWrite);
}

/** Accepts @p address when the current device addresses it: unified memory, its own allocation, a
 *  peer's virtual-memory range mapped read-write for it, or registered host memory it reads over
 *  the bus, whose device address the driver reports. */
STRINGZILLA_INLINE sz_bool_t sz_address_accessible_rocm_(void const *address) {
    int device = 0;
    hipPointerAttribute_t attributes;
    if (hipPointerGetAttributes(&attributes, address) != hipSuccess || hipGetDevice(&device) != hipSuccess)
        return sz_false_k;
    if (attributes.isManaged || attributes.type == hipMemoryTypeManaged) return sz_true_k;
    if (attributes.type == hipMemoryTypeHost) return (sz_bool_t)(attributes.devicePointer != STRINGZILLA_NULL);
    if (attributes.type != hipMemoryTypeDevice) return sz_false_k;
    return (sz_bool_t)(attributes.device == device || sz_mapped_read_write_rocm_(address, device));
}

/** Whether the current device reaches both ends of the range, as @c sz_address_accessible_rocm_
 *  accepts them, refusing a range that wraps past the address space. */
STRINGZILLA_INLINE sz_bool_t sz_memory_accessible_rocm_(void const *pointer, sz_size_t bytes) {
    sz_size_t const address = (sz_size_t)pointer;
    if (bytes > 1 && bytes - 1 > STRINGZILLA_SIZE_MAX - address) return sz_false_k;
    return (sz_bool_t)(sz_address_accessible_rocm_(pointer) &&
                       (bytes < 2 || sz_address_accessible_rocm_((void const *)(address + (bytes - 1)))));
}

/** Whether @p strings is a tape the device reaches, its payload null only when all are empty. */
STRINGZILLA_INLINE sz_bool_t sz_strings_accessible_rocm_(sz_strings_view_t const *strings) {
    sz_bool_t const wide = (sz_bool_t)(strings->layout == sz_strings_u64_tape_k);
    sz_cptr_t const data = wide ? strings->data.u64_tape.data : strings->data.u32_tape.data;
    void const *const offsets = wide ? (void const *)strings->data.u64_tape.offsets
                                     : (void const *)strings->data.u32_tape.offsets;
    sz_size_t const offsets_bytes = sz_size_saturating_mul(sz_size_saturating_add(strings->count, 1),
                                                           wide ? sizeof(sz_u64_t) : sizeof(sz_u32_t));
    // The payload's length sits in device-side offsets the host must not read,
    // so only its start is checked.
    return (sz_bool_t)(strings->layout != sz_strings_accessor_k && (!data || sz_memory_accessible_rocm_(data, 1)) &&
                       sz_memory_accessible_rocm_(offsets, offsets_bytes));
}

/*  Each allocator below is stateless, ignoring @c handle, and works on the device of its stream. */

/** Allocates unified memory on the device of @p stream, or on the current device for a null one. */
STRINGZILLA_INLINE void *sz_allocate_unified_rocm_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    void *pointer = STRINGZILLA_NULL;
    int caller = 0;
    sz_unused_(handle);
    if (stream && sz_device_enter_rocm_(stream, &caller) != sz_success_k) return STRINGZILLA_NULL;
    if (hipMallocManaged(&pointer, bytes, hipMemAttachGlobal) != hipSuccess) pointer = STRINGZILLA_NULL;
    if (stream) sz_device_leave_rocm_(caller);
    return pointer;
}

/** Allocates device memory on the device of @p stream, refusing a null stream. */
STRINGZILLA_INLINE void *sz_allocate_device_rocm_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    void *pointer = STRINGZILLA_NULL;
    int caller = 0;
    sz_unused_(handle);
    if (sz_device_enter_rocm_(stream, &caller) != sz_success_k) return STRINGZILLA_NULL;
    if (hipMallocAsync(&pointer, bytes, sz_stream_queue_rocm_(stream)) != hipSuccess) pointer = STRINGZILLA_NULL;
    sz_device_leave_rocm_(caller);
    return pointer;
}

/** Allocates host pages every device reads, through the device of @p stream or the current one. */
STRINGZILLA_INLINE void *sz_allocate_pinned_rocm_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    void *pointer = STRINGZILLA_NULL;
    int caller = 0;
    sz_unused_(handle);
    if (stream && sz_device_enter_rocm_(stream, &caller) != sz_success_k) return STRINGZILLA_NULL;
    if (hipHostMalloc(&pointer, bytes, hipHostMallocPortable) != hipSuccess) pointer = STRINGZILLA_NULL;
    if (stream) sz_device_leave_rocm_(caller);
    return pointer;
}

/**
 *  @brief Makes current the device the driver says owns @p pointer, so a block outlives its stream
 *      and a stream of another device cannot leak it.
 *
 *  @return Whether to free, false for a pointer the driver does not know.
 */
STRINGZILLA_INLINE sz_bool_t sz_free_enter_rocm_(void const *pointer, int *caller) {
    hipPointerAttribute_t attributes;
    if (hipGetDevice(caller) != hipSuccess) return sz_false_k;
    if (hipPointerGetAttributes(&attributes, pointer) != hipSuccess || attributes.type == hipMemoryTypeUnregistered) {
        sz_unused_(hipGetLastError());
        return sz_false_k;
    }
    if (attributes.device >= 0) sz_unused_(hipSetDevice(attributes.device));
    return sz_true_k;
}

/** Waits for @p stream on its own device, leaving the caller's current device as it found it. */
STRINGZILLA_INLINE sz_status_t sz_stream_synchronize_rocm_(sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = hipStreamSynchronize(sz_stream_queue_rocm_(stream)) == hipSuccess ? sz_success_k
                                                                               : sz_device_code_mismatch_k;
    sz_device_leave_rocm_(caller);
    return status;
}

/** Whether @p stream runs on the current device. */
STRINGZILLA_INLINE sz_bool_t sz_stream_is_current_rocm_(sz_stream_t stream) {
    int device = 0;
    return (sz_bool_t)(stream && hipGetDevice(&device) == hipSuccess &&
                       device == ((sz_stream_rocm_t_ const *)stream)->device);
}

/** Waits for the work queued on @p stream, whose caller joined every other one, then for everything
 *  the current device, which holds the block, runs unless @p stream runs there. */
STRINGZILLA_INLINE sz_status_t sz_free_wait_rocm_(sz_stream_t stream) {
    sz_status_t status = sz_success_k;
    if (stream) status = sz_stream_synchronize_rocm_(stream);
    if (!sz_stream_is_current_rocm_(stream) && hipDeviceSynchronize() != hipSuccess) status = sz_device_code_mismatch_k;
    return status;
}

/** Frees a unified block after @ref sz_free_wait_rocm_, even when that wait is refused. */
STRINGZILLA_INLINE void sz_free_unified_rocm_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    int caller = 0;
    sz_unused_(bytes), sz_unused_(handle);
    if (!pointer || !sz_free_enter_rocm_(pointer, &caller)) return;
    sz_unused_(sz_free_wait_rocm_(stream));
    sz_unused_(hipFree(pointer));
    sz_device_leave_rocm_(caller);
}

/** Frees a pinned block as @ref sz_free_unified_rocm_ does. */
STRINGZILLA_INLINE void sz_free_pinned_rocm_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    int caller = 0;
    sz_unused_(bytes), sz_unused_(handle);
    if (!pointer || !sz_free_enter_rocm_(pointer, &caller)) return;
    sz_unused_(sz_free_wait_rocm_(stream));
    sz_unused_(hipHostFree(pointer));
    sz_device_leave_rocm_(caller);
}

/** Frees a device block behind the work queued on @p stream, without waiting, when it runs on the
 *  block's device, or after @ref sz_free_wait_rocm_, which keeps the block when refused, as
 *  @c hipFree doesn't wait for one from @c hipMallocAsync. */
STRINGZILLA_INLINE void sz_free_device_rocm_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    int caller = 0;
    sz_unused_(bytes), sz_unused_(handle);
    if (!pointer) return;
    // The driver doesn't know a block a capturing graph allocated, so its stream names the device
    if (!sz_free_enter_rocm_(pointer, &caller) && sz_device_enter_rocm_(stream, &caller) != sz_success_k) return;
    if (sz_stream_is_current_rocm_(stream)) sz_unused_(hipFreeAsync(pointer, sz_stream_queue_rocm_(stream)));
    else if (sz_free_wait_rocm_(stream) == sz_success_k) sz_unused_(hipFree(pointer));
    sz_device_leave_rocm_(caller);
}

/** Copies @p length bytes of @p source into @p target, each in host or device memory, in order on
 *  @p stream. */
STRINGZILLA_INLINE sz_status_t sz_copy_rocm_(void *target, void const *source, sz_size_t length, sz_stream_t stream) {
    hipError_t const status = hipMemcpyAsync(target, source, length, hipMemcpyDefault, sz_stream_queue_rocm_(stream));
    return status == hipSuccess             ? sz_success_k
           : status == hipErrorInvalidValue ? sz_device_memory_mismatch_k
                                            : sz_device_code_mismatch_k;
}

/** Moves a block into a fresh one from @p allocate with a copy on @p stream in its device's scope,
 *  and waits for that copy, so a failed one leaves the old block to the caller.
 *  A null stream copies on the host, as only host-visible blocks allocate without one. */
STRINGZILLA_INLINE void *sz_reallocate_rocm_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes, void *handle,
                                             sz_stream_t stream, sz_allocate_t allocate, sz_free_t release) {
    int caller = 0;
    sz_status_t status = sz_success_k;
    if (!new_bytes) {
        release(pointer, old_bytes, handle, stream);
        return STRINGZILLA_NULL;
    }
    void *const moved = allocate(new_bytes, handle, stream);
    if (!moved || !pointer) return moved;
    if (!stream) memcpy(moved, pointer, sz_min_of_two(old_bytes, new_bytes));
    else if ((status = sz_device_enter_rocm_(stream, &caller)) == sz_success_k) {
        status = sz_copy_rocm_(moved, pointer, sz_min_of_two(old_bytes, new_bytes), stream);
        if (status == sz_success_k && hipStreamSynchronize(sz_stream_queue_rocm_(stream)) != hipSuccess)
            status = sz_device_code_mismatch_k;
        sz_device_leave_rocm_(caller);
    }
    if (status != sz_success_k) {
        release(moved, new_bytes, handle, stream);
        return STRINGZILLA_NULL;
    }
    release(pointer, old_bytes, handle, stream);
    return moved;
}

STRINGZILLA_INLINE void *sz_reallocate_unified_rocm_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                     void *handle, sz_stream_t stream) {
    return sz_reallocate_rocm_(pointer, old_bytes, new_bytes, handle, stream, &sz_allocate_unified_rocm_,
                               &sz_free_unified_rocm_);
}

STRINGZILLA_INLINE void *sz_reallocate_device_rocm_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                    void *handle, sz_stream_t stream) {
    return sz_reallocate_rocm_(pointer, old_bytes, new_bytes, handle, stream, &sz_allocate_device_rocm_,
                               &sz_free_device_rocm_);
}

STRINGZILLA_INLINE void *sz_reallocate_pinned_rocm_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                    void *handle, sz_stream_t stream) {
    return sz_reallocate_rocm_(pointer, old_bytes, new_bytes, handle, stream, &sz_allocate_pinned_rocm_,
                               &sz_free_pinned_rocm_);
}

#pragma endregion Device Memory

#pragma region Launches

/** One attribute of the current device, or zero when unanswered. */
STRINGZILLA_INLINE sz_size_t sz_device_attribute_rocm_(hipDeviceAttribute_t attribute) {
    int device = 0, value = 0;
    if (hipGetDevice(&device) != hipSuccess) return 0;
    if (hipDeviceGetAttribute(&value, attribute, device) != hipSuccess) return 0;
    return value > 0 ? (sz_size_t)value : 0;
}

/** Compute units of the current device, or zero when the runtime will not say. */
STRINGZILLA_INLINE sz_size_t sz_device_multiprocessors_rocm_(void) {
    return sz_device_attribute_rocm_(hipDeviceAttributeMultiprocessorCount);
}

/** Lanes per wavefront on the current device: 64 on GFX9, 32 on GFX10 and newer, 64 unanswered. */
STRINGZILLA_INLINE sz_size_t sz_device_wavefront_lanes_rocm_(void) {
    sz_size_t const lanes = sz_device_attribute_rocm_(hipDeviceAttributeWarpSize);
    return lanes ? lanes : 64;
}

/** Threads one compute unit of the current device keeps resident, or zero. */
STRINGZILLA_INLINE sz_size_t sz_device_threads_per_multiprocessor_rocm_(void) {
    return sz_device_attribute_rocm_(hipDeviceAttributeMaxThreadsPerMultiProcessor);
}

/** Shared memory one block of the current device gets, or zero. */
STRINGZILLA_INLINE sz_size_t sz_device_shared_bytes_per_block_rocm_(void) {
    return sz_device_attribute_rocm_(hipDeviceAttributeMaxSharedMemoryPerBlock);
}

/** Free bytes of the current device's memory, or zero when the runtime will not say. */
STRINGZILLA_INLINE sz_size_t sz_device_free_bytes_rocm_(void) {
    size_t free_bytes = 0, total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return 0;
    return (sz_size_t)free_bytes;
}

/** Blocks of @p threads running @p kernel with @p shared_bytes of dynamic shared memory that one
 *  compute unit keeps resident, or zero. */
STRINGZILLA_INLINE sz_size_t sz_resident_blocks_rocm_(void const *kernel, sz_size_t threads, sz_size_t shared_bytes) {
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, (int)threads, shared_bytes) != hipSuccess)
        return 0;
    return blocks > 0 ? (sz_size_t)blocks : 0;
}

/** The block size of @p kernel landing the most resident threads per compute unit, from powers of
 *  two between 64 and @p ceiling, ties going to the wider block, or @p fallback unanswered. */
STRINGZILLA_INLINE sz_size_t sz_block_size_rocm_(void const *kernel, sz_size_t shared_bytes, sz_size_t ceiling,
                                                 sz_size_t fallback) {
    sz_size_t block_size = fallback, most_threads = 0, candidate;
    hipFuncAttributes attributes;
    if (hipFuncGetAttributes(&attributes, kernel) != hipSuccess) return fallback;
    if ((sz_size_t)attributes.maxThreadsPerBlock < ceiling) ceiling = (sz_size_t)attributes.maxThreadsPerBlock;
    for (candidate = 64; candidate <= ceiling; candidate *= 2) {
        sz_size_t const threads = sz_resident_blocks_rocm_(kernel, candidate, shared_bytes) * candidate;
        if (threads >= most_threads && threads != 0) most_threads = threads, block_size = candidate;
    }
    return block_size;
}

/** Launches @p kernel over @p grid blocks of @p block threads on @p stream, its arguments passed by
 *  address. The runtime's own error stays readable through @c hipGetLastError. */
STRINGZILLA_INLINE sz_status_t sz_launch_rocm_(void const *kernel, dim3 grid, dim3 block, void **arguments,
                                               sz_size_t shared_bytes, sz_stream_t stream) {
    hipStream_t const queue = sz_stream_queue_rocm_(stream);
    return hipLaunchKernel(kernel, grid, block, arguments, shared_bytes, queue) == hipSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Launches @p kernel like @ref sz_launch_rocm_, every block of @p grid resident at once, so blocks
 *  may wait on one another. */
STRINGZILLA_INLINE sz_status_t sz_launch_cooperative_rocm_(void const *kernel, dim3 grid, dim3 block, void **arguments,
                                                           sz_size_t shared_bytes, sz_stream_t stream) {
    hipStream_t const queue = sz_stream_queue_rocm_(stream);
    return hipLaunchCooperativeKernel(kernel, grid, block, arguments, shared_bytes, queue) == hipSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Sets @p length bytes at device-reachable @p target to @p value, in order on @p stream. */
STRINGZILLA_INLINE sz_status_t sz_fill_rocm_(void *target, sz_size_t length, sz_u8_t value, sz_stream_t stream) {
    return hipMemsetAsync(target, value, length, sz_stream_queue_rocm_(stream)) == hipSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Copies the host side of @p tables into the stream's device memory, waiting for the copy so a
 *  verb on any stream of the device reads it whole. @c sz_free_device_rocm_ releases the copy. */
STRINGZILLA_INLINE sz_status_t sz_engine_mirror_rocm_(sz_engine_tables_t *tables, sz_stream_t stream) {
    sz_status_t status;
    tables->device = sz_allocate_device_rocm_(tables->bytes, STRINGZILLA_NULL, stream);
    if (!tables->device) return sz_bad_alloc_k;
    status = sz_copy_rocm_(tables->device, tables->host, tables->bytes, stream);
    if (status == sz_success_k && hipStreamSynchronize(sz_stream_queue_rocm_(stream)) != hipSuccess)
        status = sz_device_code_mismatch_k;
    if (status == sz_success_k) return status;
    sz_free_device_rocm_(tables->device, tables->bytes, STRINGZILLA_NULL, stream);
    tables->device = STRINGZILLA_NULL;
    return status;
}

/** Releases the record @p stream and its normalization tables, destroying its queue once
 *  the work on it completes unless the caller adopted it; a null stream is left alone. */
STRINGZILLA_INLINE void sz_stream_free_rocm_(sz_stream_t stream) {
    if (!stream) return;
    sz_stream_rocm_t_ *const record = (sz_stream_rocm_t_ *)stream;
    sz_allocator_t heap;
    int caller = 0;
    if (sz_device_enter_rocm_(stream, &caller) == sz_success_k) {
        if (record->utf8_normalize_tables) sz_unused_(hipFree(record->utf8_normalize_tables));
        if (record->owned_queue) sz_unused_(hipStreamDestroy(record->owned_queue));
        sz_device_leave_rocm_(caller);
    }
    if (sz_allocator_init_heap(&heap) != sz_success_k) return;
    heap.free(record, sizeof(sz_stream_rocm_t_), heap.handle, STRINGZILLA_NULL);
}

#pragma endregion Launches

#pragma region Devices

/** How many ROCm devices the runtime sees, or zero. */
STRINGZILLA_INLINE sz_size_t sz_count_devices_rocm_(void) {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess ? (sz_size_t)count : 0;
}

/** The capabilities ROCm device @p ordinal runs, by the architecture its runtime names: @c cdna3 on
 *  gfx942, @c cdna4 on gfx950, and @c cdna5 on both gfx1250 and gfx1251. */
STRINGZILLA_INLINE sz_status_t sz_capabilities_detected_rocm_(sz_size_t ordinal, sz_capability_t *capabilities) {
    hipDeviceProp_t properties;
    *capabilities = 0;
    if (ordinal >= sz_count_devices_rocm_()) return sz_missing_gpu_k;
    if (hipGetDeviceProperties(&properties, (int)ordinal) != hipSuccess) return sz_device_code_mismatch_k;
    if (properties.multiProcessorCount <= 0) return sz_success_k;
    sz_cptr_t const name = properties.gcnArchName;
    *capabilities = sz_cap_rocm_k;
    if (sz_equal_serial_(name, "gfx942", 6)) *capabilities |= sz_cap_cdna3_k;
    if (sz_equal_serial_(name, "gfx950", 6)) *capabilities |= sz_cap_cdna4_k;
    if (sz_equal_serial_(name, "gfx1250", 7) || sz_equal_serial_(name, "gfx1251", 7)) *capabilities |= sz_cap_cdna5_k;
    return sz_success_k;
}

/** Fills a record for @p queue on device @p device, which destroys @p owned_queue when freed. */
STRINGZILLA_INLINE sz_status_t sz_stream_fill_rocm_(hipStream_t queue, int device, hipStream_t owned_queue,
                                                    sz_stream_t *stream) {
    sz_allocator_t heap;
    sz_stream_rocm_t_ *record;
    if (sz_allocator_init_heap(&heap) != sz_success_k) return sz_bad_alloc_k;
    record = (sz_stream_rocm_t_ *)heap.allocate(sizeof(sz_stream_rocm_t_), heap.handle, STRINGZILLA_NULL);
    if (!record) return sz_bad_alloc_k;
    record->queue = queue, record->device = device;
    record->owned_queue = owned_queue, record->utf8_normalize_tables = STRINGZILLA_NULL;
    *stream = (sz_stream_t)record;
    return sz_success_k;
}

/** Creates a stream record on ROCm device @p ordinal, keeping the caller's current device. */
STRINGZILLA_INLINE sz_status_t sz_stream_init_rocm_(sz_size_t ordinal, sz_stream_t *stream) {
    int caller = 0;
    sz_status_t status = sz_success_k;
    hipStream_t created = STRINGZILLA_NULL;
    *stream = STRINGZILLA_NULL;
    if (ordinal >= sz_count_devices_rocm_()) return sz_missing_gpu_k;
    if (hipGetDevice(&caller) != hipSuccess || hipSetDevice((int)ordinal) != hipSuccess) return sz_missing_gpu_k;
    if (hipStreamCreate(&created) != hipSuccess) status = sz_bad_alloc_k;
    if (status == sz_success_k) status = sz_stream_fill_rocm_(created, (int)ordinal, created, stream);
    if (status != sz_success_k && created) sz_unused_(hipStreamDestroy(created));
    sz_device_leave_rocm_(caller);
    return status;
}

/** Wraps the caller's @c hipStream_t @p vendor_stream of device @p ordinal in a record, null for
 *  that device's default queue. */
STRINGZILLA_INLINE sz_status_t sz_stream_adopt_rocm_(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    int caller = 0, device = 0;
    hipStreamCaptureStatus capture;
    *stream = STRINGZILLA_NULL;
    if (ordinal >= sz_count_devices_rocm_()) return sz_missing_gpu_k;
    if (hipGetDevice(&caller) != hipSuccess || hipSetDevice((int)ordinal) != hipSuccess) return sz_missing_gpu_k;
    // A capturing queue records the upload of the record's tables, which verbs then read empty. The
    // default queue can't capture, but using it voids the captures of blocking ones.
    hipError_t const queried = hipStreamIsCapturing((hipStream_t)vendor_stream, &capture);
    sz_bool_t const capturing = (sz_bool_t)(queried == hipErrorStreamCaptureImplicit ||
                                            (queried == hipSuccess && capture != hipStreamCaptureStatusNone));
    sz_bool_t const reachable = (sz_bool_t)(!capturing && queried == hipSuccess &&
                                            hipStreamGetDevice((hipStream_t)vendor_stream, &device) == hipSuccess &&
                                            device == (int)ordinal);
    sz_device_leave_rocm_(caller);
    if (capturing) return sz_device_code_mismatch_k;
    if (!reachable) return sz_device_memory_mismatch_k;
    return sz_stream_fill_rocm_((hipStream_t)vendor_stream, device, STRINGZILLA_NULL, stream);
}

#if (STRINGZILLA_HEADER_ONLY || STRINGZILLA_TARGET_ROCM) && \
    (STRINGZILLA_FAMILY_UTF8_NORMALIZE || STRINGZILLA_FAMILY_STRINGS)

/** Uploads every table the device lookups read into one block of the new record @p stream, one copy
 *  per table queued on it, so no verb allocates; a refusal frees the record and nulls @p stream. */
STRINGZILLA_INLINE sz_status_t sz_utf8_normalize_tables_upload_rocm_(sz_stream_t *stream) {
    sz_stream_rocm_t_ *const record = (sz_stream_rocm_t_ *)*stream;
    sz_utf8_normalize_table_copy_simt_t copies[10];
    sz_size_t const bytes = sz_utf8_normalize_tables_place_simt_(STRINGZILLA_NULL, STRINGZILLA_NULL, copies);
    void *block = STRINGZILLA_NULL;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(*stream, &caller);
    if (status == sz_success_k) {
        // The record frees them with `hipFree`, which waits for no block of `hipMallocAsync`
        if (hipMalloc(&block, bytes) != hipSuccess) block = STRINGZILLA_NULL, status = sz_bad_alloc_k;
        // The sources are static tables living as long as the process,
        // so the queued copies may read them late.
        for (sz_size_t index = 0; index != 10 && status == sz_success_k; ++index)
            status = sz_copy_rocm_(sz_advance_bytes_(block, copies[index].offset), copies[index].source,
                                   copies[index].bytes, *stream);
        sz_device_leave_rocm_(caller);
    }
    record->utf8_normalize_tables = block;
    if (status == sz_success_k) return status;
    sz_stream_free_rocm_(*stream);
    *stream = STRINGZILLA_NULL;
    return status;
}
#else
STRINGZILLA_INLINE sz_status_t sz_utf8_normalize_tables_upload_rocm_(sz_stream_t *stream) {
    sz_unused_(stream);
    return sz_success_k;
}
#endif

#if STRINGZILLA_HEADER_ONLY
STRINGZILLA_API sz_status_t sz_stream_init_rocm(sz_size_t ordinal, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_init_rocm_(ordinal, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_rocm_(stream) : status;
}
STRINGZILLA_API sz_status_t sz_stream_adopt_rocm(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_adopt_rocm_(ordinal, vendor_stream, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_rocm_(stream) : status;
}
STRINGZILLA_API void sz_stream_free_rocm(sz_stream_t stream) { sz_stream_free_rocm_(stream); }
STRINGZILLA_API sz_status_t sz_stream_synchronize_rocm(sz_stream_t stream) {
    return sz_stream_synchronize_rocm_(stream);
}
#endif

#pragma endregion Devices

/*  Every step stays inside its own 32 lanes, so a 64-wide wavefront runs two groups of the shared
 *  walks side by side. */
#pragma region Device Primitives

/** Lane <tt>lane - delta</tt>'s @p value among this thread's 32 lanes, a lane's own below @p delta. */
STRINGZILLA_DEVICE sz_u32_t sz_shuffle_up_rocm_(sz_u32_t value, unsigned delta) { return __shfl_up(value, delta, 32); }

/** Lane <tt>lane + delta</tt>'s @p value among this thread's 32 lanes, a lane's own past the last. */
STRINGZILLA_DEVICE int sz_shuffle_down_rocm_(int value, unsigned delta) { return __shfl_down(value, delta, 32); }

/** Lane @p lane 's @p value among this thread's 32 lanes. */
STRINGZILLA_DEVICE sz_u32_t sz_shuffle_index_rocm_(sz_u32_t value, unsigned lane) {
    return __shfl(value, (int)lane, 32);
}

/** Lane <tt>lane - delta</tt>'s @p value within this lane's aligned group of @p width lanes, a lane's own
 *  below @p delta. */
STRINGZILLA_DEVICE sz_u32_t sz_group_shuffle_up_rocm_(sz_u32_t value, unsigned delta, unsigned width) {
    return __shfl_up(value, delta, (int)width);
}

/** Lane @p lane 's @p value within this lane's aligned group of @p width lanes. */
STRINGZILLA_DEVICE sz_u32_t sz_group_shuffle_index_rocm_(sz_u32_t value, unsigned lane, unsigned width) {
    return __shfl(value, (int)lane, (int)width);
}

/** Lane zero's @p value across this thread's 32 lanes. */
STRINGZILLA_DEVICE sz_u32_t sz_lanes_broadcast_rocm_(sz_u32_t value) { return __shfl(value, 0, 32); }

/** Whether @p predicate holds on any of this thread's 32 lanes, from its half of the ballot. */
STRINGZILLA_DEVICE int sz_lanes_any_rocm_(int predicate) {
    return ((__ballot(predicate) >> (__lane_id() & 32u)) & 0xFFFFFFFFull) != 0;
}

/** A bit per lane of this thread's 32, set where @p predicate holds, from its half of a ballot. */
STRINGZILLA_DEVICE sz_u32_t sz_lanes_ballot_rocm_(int predicate) {
    return (sz_u32_t)(__ballot(predicate) >> (__lane_id() & 32u));
}

/** The lowest of this thread's 32 lanes where @p predicate holds, or 32 where it holds on none,
 *  from its half of the ballot. */
STRINGZILLA_DEVICE unsigned sz_lanes_first_rocm_(int predicate) {
    sz_u32_t const half = sz_lanes_ballot_rocm_(predicate);
    return half ? (unsigned)sz_u32_ctz_simt_(half) : 32u;
}

/** How many of this thread's 32 lanes below it @p predicate holds on, from its ballot half. */
STRINGZILLA_DEVICE unsigned sz_lanes_below_rocm_(int predicate) {
    return (unsigned)sz_u32_popcount_simt_(sz_lanes_ballot_rocm_(predicate) & ((1u << (__lane_id() & 31u)) - 1u));
}

/** The sum of @p value over this lane and every lane below it among this thread's 32 lanes. */
STRINGZILLA_DEVICE sz_u32_t sz_u32_lanes_prefix_sum_rocm_(sz_u32_t value) {
    unsigned const lane = __lane_id() & 31u;
    for (unsigned delta = 1; delta != 32; delta <<= 1) {
        sz_u32_t const below = __shfl_up(value, delta, 32);
        if (lane >= delta) value += below;
    }
    return value;
}

/** @ref sz_u32_lanes_prefix_sum_rocm_ over 64-bit values, each step two @c ds_bpermute . */
STRINGZILLA_DEVICE sz_u64_t sz_u64_lanes_prefix_sum_rocm_(sz_u64_t value) {
    unsigned const lane = __lane_id() & 31u;
    for (unsigned delta = 1; delta != 32; delta <<= 1) {
        sz_u64_t const below = __shfl_up(value, delta, 32);
        if (lane >= delta) value += below;
    }
    return value;
}

/** The sum of @p value over this thread's 32 lanes, in every one of them, two cross-lane moves per
 *  step. */
STRINGZILLA_DEVICE sz_u64_t sz_u64_lanes_sum_rocm_(sz_u64_t value) {
    for (unsigned delta = 16; delta != 0; delta >>= 1) value += __shfl_xor(value, (int)delta, 32);
    return value;
}

/** The least of @p value over this lane and every lane below it among this thread's 32 lanes. */
STRINGZILLA_DEVICE sz_i32_t sz_i32_lanes_prefix_min_rocm_(sz_i32_t value) {
    unsigned const lane = __lane_id() & 31u;
    for (unsigned delta = 1; delta != 32; delta <<= 1) {
        sz_i32_t const below = __shfl_up(value, delta, 32);
        if (lane >= delta && below < value) value = below;
    }
    return value;
}

/** Adds one to @p counter for this lane, returning the count before it, one atomic per lane, as no
 *  AMD wavefront matches lanes by value. */
STRINGZILLA_DEVICE sz_u32_t sz_u32_increment_rocm_(sz_u32_t *counter) { return atomicAdd(counter, 1u); }

/** Orders this thread's lanes and their memory at this point: a wavefront runs in lockstep, so only
 *  the wavefront-scoped fences and the compiler's scheduling barrier between them are needed. */
STRINGZILLA_DEVICE void sz_group_sync_rocm_(void) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/** @ref sz_block_scan_simt_ over the 32-lane halves of a block of @p threads, scanning through
 *  @c ds_bpermute . */
STRINGZILLA_DEVICE sz_size_t sz_block_scan_rocm_(sz_size_t value, sz_size_t *shared, sz_size_t *total,
                                                 unsigned threads) {
    return sz_block_scan_simt_(value, shared, total, 32, threads, sz_u64_lanes_prefix_sum_rocm_);
}

/** @ref sz_block_scan_bounded_simt_ over the 32-lane halves of a block of @p threads, @p shared
 *  taken as 32-bit entries. */
STRINGZILLA_DEVICE sz_size_t sz_block_scan_bounded_rocm_(sz_size_t value, sz_size_t *shared, sz_size_t *total,
                                                         unsigned threads) {
    return sz_block_scan_bounded_simt_(value, (sz_u32_t *)shared, total, 32, threads, sz_u32_lanes_prefix_sum_rocm_);
}

/** @ref sz_block_sum_simt_ over the 32-lane halves of a block of @p threads. */
STRINGZILLA_DEVICE sz_size_t sz_block_sum_rocm_(sz_size_t value, sz_size_t *shared, unsigned threads) {
    return sz_block_sum_simt_(value, shared, 32, threads, sz_u64_lanes_prefix_sum_rocm_);
}

/** @ref sz_chain_look_back_simt_ over the block's first 32 lanes. */
STRINGZILLA_DEVICE sz_size_t sz_chain_look_back_rocm_(sz_u64_t *states, sz_size_t ticket, sz_size_t total) {
    return sz_chain_look_back_simt_(states, ticket, total, sz_lanes_ballot_rocm_, sz_u64_lanes_prefix_sum_rocm_);
}

#pragma endregion Device Primitives

/*  Scans within each row of 16 lanes that move values between lanes with DPP rather than through
 *  the LDS crossbar @c ds_bpermute takes. Every AMD generation has them; carrying the row totals
 *  across a wavefront differs by generation, so it lives in <tt>strings/cdna3.cuh</tt> and
 *  <tt>strings/cdna5.cuh</tt>. Every move names its operation's identity as the value it leaves where
 *  its row is masked off or its source lane falls outside the row, so @c update_dpp , never
 *  @c mov_dpp . Every lane of the wavefront calls a step at once. */
#pragma region Row Scans

enum {

    /** The DPP control keeping every lane's own value, the row mask alone picking rows. */
    sz_dpp_identity_rocm_k = 0xE4,

    /** The DPP control moving every lane's value up its row of 16 lanes, by the count added. */
    sz_dpp_row_shift_up_rocm_k = 0x110,
};

/** The sum of @p value over this lane and every lane below it within its row of 16 lanes. */
STRINGZILLA_DEVICE sz_u32_t sz_u32_rows_prefix_sum_rocm_(sz_u32_t value) {
    value += __builtin_amdgcn_update_dpp(0u, value, sz_dpp_row_shift_up_rocm_k + 1, 0xF, 0xF, false);
    value += __builtin_amdgcn_update_dpp(0u, value, sz_dpp_row_shift_up_rocm_k + 2, 0xF, 0xF, false);
    value += __builtin_amdgcn_update_dpp(0u, value, sz_dpp_row_shift_up_rocm_k + 4, 0xF, 0xF, false);
    value += __builtin_amdgcn_update_dpp(0u, value, sz_dpp_row_shift_up_rocm_k + 8, 0xF, 0xF, false);
    return value;
}

/** @ref sz_u32_rows_prefix_sum_rocm_ over 64-bit values, each move two DPP moves. */
STRINGZILLA_DEVICE sz_u64_t sz_u64_rows_prefix_sum_rocm_(sz_u64_t value) {
    value += __builtin_amdgcn_update_dpp((sz_u64_t)0, value, sz_dpp_row_shift_up_rocm_k + 1, 0xF, 0xF, false);
    value += __builtin_amdgcn_update_dpp((sz_u64_t)0, value, sz_dpp_row_shift_up_rocm_k + 2, 0xF, 0xF, false);
    value += __builtin_amdgcn_update_dpp((sz_u64_t)0, value, sz_dpp_row_shift_up_rocm_k + 4, 0xF, 0xF, false);
    value += __builtin_amdgcn_update_dpp((sz_u64_t)0, value, sz_dpp_row_shift_up_rocm_k + 8, 0xF, 0xF, false);
    return value;
}

/** The least of @p value over this lane and every lane below it within its row of 16 lanes. */
STRINGZILLA_DEVICE sz_i32_t sz_i32_rows_prefix_min_rocm_(sz_i32_t value) {
    sz_i32_t below;
    below = __builtin_amdgcn_update_dpp(0x7FFFFFFF, value, sz_dpp_row_shift_up_rocm_k + 1, 0xF, 0xF, false);
    value = below < value ? below : value;
    below = __builtin_amdgcn_update_dpp(0x7FFFFFFF, value, sz_dpp_row_shift_up_rocm_k + 2, 0xF, 0xF, false);
    value = below < value ? below : value;
    below = __builtin_amdgcn_update_dpp(0x7FFFFFFF, value, sz_dpp_row_shift_up_rocm_k + 4, 0xF, 0xF, false);
    value = below < value ? below : value;
    below = __builtin_amdgcn_update_dpp(0x7FFFFFFF, value, sz_dpp_row_shift_up_rocm_k + 8, 0xF, 0xF, false);
    return below < value ? below : value;
}

#pragma endregion Row Scans

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_ROCM_CUH_
