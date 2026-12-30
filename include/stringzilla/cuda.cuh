/**
 *  @file include/stringzilla/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief The CUDA runtime as the library's CUDA host code drives it: the device scope an engine
 *      call runs in, the memory both sides address, the launches, the streams and the producers,
 *      and the cross-lane steps its kernels hand the shared walks.
 *
 *  Every call runs on the device of the stream record it is given, which @c sz_device_enter_cuda_
 *  makes current for its duration; a null stream names the CPU, so a CUDA call refuses it.
 *
 *  Only nvcc sees past the guard, and nothing here is shared with ROCm, whose twins live in
 *  <tt>rocm.cuh</tt> under their own names, so a library holding both vendors links one body per name.
 *  Written in C, as every <tt>.cuh</tt> in this library is: the only construct a C compiler would not take
 *  is the <tt>extern "C"</tt> that lets a C dispatch unit link against it.
 *
 *  @sa include/stringzilla/rocm.cuh
 *  @sa include/stringzilla/types.cuh
 */
#ifndef STRINGZILLA_CUDA_CUH_
#define STRINGZILLA_CUDA_CUH_

#include "stringzilla/types.cuh"      // `sz_u32_popcount_simt_`
#include "stringzilla/capabilities.h" // `sz_cap_cuda_k`, `sz_cap_ampere_k`

#if STRINGZILLA_ARCH_CUDA_
#include <cuda.h>         // `CUmemLocation`, `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`
#include <cuda_runtime.h> // `cudaLaunchKernel`, `cudaMallocManaged`, `cudaSetDevice`

#if (STRINGZILLA_HEADER_ONLY || STRINGZILLA_TARGET_CUDA) && \
    (STRINGZILLA_FAMILY_UTF8_NORMALIZE || STRINGZILLA_FAMILY_STRINGS)
#include "stringzilla/utf8_normalize/simt.cuh" // `sz_utf8_normalize_tables_place_simt_`
#endif

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Device Memory

/** A stream this library made or adopted. Freeing it destroys @c owned_queue, null for an adopted
 *  queue, and the normalization tables @c utf8_normalize_tables uploaded. */
typedef struct sz_stream_cuda_t_ {
    cudaStream_t queue;
    int device;
    cudaStream_t owned_queue;
    void *utf8_normalize_tables;
} sz_stream_cuda_t_;

/** The @c cudaStream_t of a stream record. */
STRINGZILLA_INLINE cudaStream_t sz_stream_queue_cuda_(sz_stream_t stream) {
    return ((sz_stream_cuda_t_ const *)stream)->queue;
}

/**
 *  @brief Makes the device of the record @p stream current for one call, keeping the caller's
 *      device in @p caller.
 *
 *  The runtime keeps each device's primary context from its first use, so switching is two runtime
 *  calls and the thread's device is restored by @ref sz_device_leave_cuda_ rather than left behind.
 *
 *  @param[in] stream A @c sz_stream_init_cuda or @c sz_stream_adopt_cuda record naming its device.
 *  @return @c sz_success_k, or @c sz_missing_gpu_k for a null stream or a device the runtime
 *      cannot make current, which leaves the caller's device current.
 */
STRINGZILLA_INLINE sz_status_t sz_device_enter_cuda_(sz_stream_t stream, int *caller) {
    if (!stream) return sz_missing_gpu_k;
    sz_stream_cuda_t_ const *const record = (sz_stream_cuda_t_ const *)stream;
    if (cudaGetDevice(caller) != cudaSuccess) return sz_missing_gpu_k;
    return cudaSetDevice(record->device) == cudaSuccess ? sz_success_k : sz_missing_gpu_k;
}

/** Makes @p caller current again, closing the scope @c sz_device_enter_cuda_ opened. */
STRINGZILLA_INLINE void sz_device_leave_cuda_(int caller) { sz_unused_(cudaSetDevice(caller)); }

typedef CUresult (*sz_memory_access_cuda_t)(unsigned long long *, CUmemLocation const *, CUdeviceptr);

/** The driver's @c cuMemGetAccess, resolved through the runtime so nothing links against the driver
 *  library, or null when the driver lacks it. */
STRINGZILLA_INLINE sz_memory_access_cuda_t sz_memory_access_resolve_cuda_(void) {
    void *entry = STRINGZILLA_NULL;
    enum cudaDriverEntryPointQueryResult found;
    if (cudaGetDriverEntryPointByVersion("cuMemGetAccess", &entry, 12000, cudaEnableDefault, &found) != cudaSuccess ||
        found != cudaDriverEntryPointSuccess)
        return STRINGZILLA_NULL;
    return (sz_memory_access_cuda_t)entry;
}

/** Whether @p address lies in a virtual-memory range another device owns that @p device may read
 *  and write, as @c cuMemSetAccess grants for peer views. */
STRINGZILLA_INLINE sz_bool_t sz_mapped_read_write_cuda_(void const *address, int device) {
    sz_memory_access_cuda_t const access = sz_memory_access_resolve_cuda_();
    unsigned long long flags = 0;
    CUmemLocation location;
    location.type = CU_MEM_LOCATION_TYPE_DEVICE, location.id = device;
    return (sz_bool_t)(access && access(&flags, &location, (CUdeviceptr)address) == CUDA_SUCCESS &&
                       flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
}

/** Accepts @p address when the current device addresses it: unified memory, its own allocation, a
 *  peer's virtual-memory range mapped read-write for it, or registered host memory it reads over
 *  the bus, whose device address the driver reports. */
STRINGZILLA_INLINE sz_bool_t sz_address_accessible_cuda_(void const *address) {
    int device = 0;
    cudaPointerAttributes attributes;
    if (cudaPointerGetAttributes(&attributes, address) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess)
        return sz_false_k;
    if (attributes.type == cudaMemoryTypeManaged) return sz_true_k;
    if (attributes.type == cudaMemoryTypeHost) return (sz_bool_t)(attributes.devicePointer != STRINGZILLA_NULL);
    if (attributes.type != cudaMemoryTypeDevice) return sz_false_k;
    return (sz_bool_t)(attributes.device == device || sz_mapped_read_write_cuda_(address, device));
}

/** Whether the current device reaches both ends of the range, as @c sz_address_accessible_cuda_
 *  accepts them, refusing a range that wraps past the address space. */
STRINGZILLA_INLINE sz_bool_t sz_memory_accessible_cuda_(void const *pointer, sz_size_t bytes) {
    sz_size_t const address = (sz_size_t)pointer;
    if (bytes > 1 && bytes - 1 > STRINGZILLA_SIZE_MAX - address) return sz_false_k;
    return (sz_bool_t)(sz_address_accessible_cuda_(pointer) &&
                       (bytes < 2 || sz_address_accessible_cuda_((void const *)(address + (bytes - 1)))));
}

/** Whether @p strings is a tape the device reaches, its payload null only when all are empty. */
STRINGZILLA_INLINE sz_bool_t sz_strings_accessible_cuda_(sz_strings_view_t const *strings) {
    sz_bool_t const wide = (sz_bool_t)(strings->layout == sz_strings_u64_tape_k);
    sz_cptr_t const data = wide ? strings->data.u64_tape.data : strings->data.u32_tape.data;
    void const *const offsets = wide ? (void const *)strings->data.u64_tape.offsets
                                     : (void const *)strings->data.u32_tape.offsets;
    sz_size_t const offsets_bytes = sz_size_saturating_mul(sz_size_saturating_add(strings->count, 1),
                                                           wide ? sizeof(sz_u64_t) : sizeof(sz_u32_t));
    // The payload's length sits in device-side offsets the host must not read,
    // so only its start is checked.
    return (sz_bool_t)(strings->layout != sz_strings_accessor_k && (!data || sz_memory_accessible_cuda_(data, 1)) &&
                       sz_memory_accessible_cuda_(offsets, offsets_bytes));
}

/*  Each allocator below is stateless, ignoring @c handle, and works on the device of its stream. */

/** Allocates unified memory on the device of @p stream, or on the current device for a null one. */
STRINGZILLA_INLINE void *sz_allocate_unified_cuda_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    void *pointer = STRINGZILLA_NULL;
    int caller = 0;
    sz_unused_(handle);
    if (stream && sz_device_enter_cuda_(stream, &caller) != sz_success_k) return STRINGZILLA_NULL;
    if (cudaMallocManaged(&pointer, bytes, cudaMemAttachGlobal) != cudaSuccess) pointer = STRINGZILLA_NULL;
    if (stream) sz_device_leave_cuda_(caller);
    return pointer;
}

/** Allocates device memory on the device of @p stream, refusing a null stream. */
STRINGZILLA_INLINE void *sz_allocate_device_cuda_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    void *pointer = STRINGZILLA_NULL;
    int caller = 0;
    sz_unused_(handle);
    if (sz_device_enter_cuda_(stream, &caller) != sz_success_k) return STRINGZILLA_NULL;
    if (cudaMallocAsync(&pointer, bytes, sz_stream_queue_cuda_(stream)) != cudaSuccess) pointer = STRINGZILLA_NULL;
    sz_device_leave_cuda_(caller);
    return pointer;
}

/** Allocates host pages every device reads, through the device of @p stream or the current one. */
STRINGZILLA_INLINE void *sz_allocate_pinned_cuda_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    void *pointer = STRINGZILLA_NULL;
    int caller = 0;
    sz_unused_(handle);
    if (stream && sz_device_enter_cuda_(stream, &caller) != sz_success_k) return STRINGZILLA_NULL;
    if (cudaHostAlloc(&pointer, bytes, cudaHostAllocPortable) != cudaSuccess) pointer = STRINGZILLA_NULL;
    if (stream) sz_device_leave_cuda_(caller);
    return pointer;
}

/**
 *  @brief Makes current the device the driver says owns @p pointer, so a block outlives its stream
 *      and a stream of another device cannot leak it.
 *
 *  @return Whether to free, false for a pointer the driver does not know.
 */
STRINGZILLA_INLINE sz_bool_t sz_free_enter_cuda_(void const *pointer, int *caller) {
    cudaPointerAttributes attributes;
    if (cudaGetDevice(caller) != cudaSuccess) return sz_false_k;
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess ||
        attributes.type == cudaMemoryTypeUnregistered) {
        sz_unused_(cudaGetLastError());
        return sz_false_k;
    }
    if (attributes.device >= 0) sz_unused_(cudaSetDevice(attributes.device));
    return sz_true_k;
}

/** Waits for @p stream on its own device, leaving the caller's current device as it found it. */
STRINGZILLA_INLINE sz_status_t sz_stream_synchronize_cuda_(sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = cudaStreamSynchronize(sz_stream_queue_cuda_(stream)) == cudaSuccess ? sz_success_k
                                                                                 : sz_device_code_mismatch_k;
    sz_device_leave_cuda_(caller);
    return status;
}

/** Whether @p stream runs on the current device. */
STRINGZILLA_INLINE sz_bool_t sz_stream_is_current_cuda_(sz_stream_t stream) {
    int device = 0;
    return (sz_bool_t)(stream && cudaGetDevice(&device) == cudaSuccess &&
                       device == ((sz_stream_cuda_t_ const *)stream)->device);
}

/** Waits for the work queued on @p stream, whose caller joined every other one, then for everything
 *  the current device, which holds the block, runs unless @p stream runs there. */
STRINGZILLA_INLINE sz_status_t sz_free_wait_cuda_(sz_stream_t stream) {
    sz_status_t status = sz_success_k;
    if (stream) status = sz_stream_synchronize_cuda_(stream);
    if (!sz_stream_is_current_cuda_(stream) && cudaDeviceSynchronize() != cudaSuccess)
        status = sz_device_code_mismatch_k;
    return status;
}

/** Frees a unified block after @ref sz_free_wait_cuda_, even when that wait is refused. */
STRINGZILLA_INLINE void sz_free_unified_cuda_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    int caller = 0;
    sz_unused_(bytes), sz_unused_(handle);
    if (!pointer || !sz_free_enter_cuda_(pointer, &caller)) return;
    sz_unused_(sz_free_wait_cuda_(stream));
    sz_unused_(cudaFree(pointer));
    sz_device_leave_cuda_(caller);
}

/** Frees a pinned block as @ref sz_free_unified_cuda_ does. */
STRINGZILLA_INLINE void sz_free_pinned_cuda_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    int caller = 0;
    sz_unused_(bytes), sz_unused_(handle);
    if (!pointer || !sz_free_enter_cuda_(pointer, &caller)) return;
    sz_unused_(sz_free_wait_cuda_(stream));
    sz_unused_(cudaFreeHost(pointer));
    sz_device_leave_cuda_(caller);
}

/** Frees a device block behind the work queued on @p stream, without waiting, when it runs on the
 *  block's device, or after @ref sz_free_wait_cuda_, which keeps the block when refused, as
 *  @c cudaFree doesn't wait for one from @c cudaMallocAsync. */
STRINGZILLA_INLINE void sz_free_device_cuda_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    int caller = 0;
    sz_unused_(bytes), sz_unused_(handle);
    if (!pointer) return;
    // The driver doesn't know a block a capturing graph allocated, so its stream names the device
    if (!sz_free_enter_cuda_(pointer, &caller) && sz_device_enter_cuda_(stream, &caller) != sz_success_k) return;
    if (sz_stream_is_current_cuda_(stream)) sz_unused_(cudaFreeAsync(pointer, sz_stream_queue_cuda_(stream)));
    else if (sz_free_wait_cuda_(stream) == sz_success_k) sz_unused_(cudaFree(pointer));
    sz_device_leave_cuda_(caller);
}

/** Copies @p length bytes of @p source into @p target, each in host or device memory, in order on
 *  @p stream. */
STRINGZILLA_INLINE sz_status_t sz_copy_cuda_(void *target, void const *source, sz_size_t length, sz_stream_t stream) {
    cudaError_t const status = cudaMemcpyAsync(target, source, length, cudaMemcpyDefault,
                                               sz_stream_queue_cuda_(stream));
    return status == cudaSuccess             ? sz_success_k
           : status == cudaErrorInvalidValue ? sz_device_memory_mismatch_k
                                             : sz_device_code_mismatch_k;
}

/** Moves a block into a fresh one from @p allocate with a copy on @p stream in its device's scope,
 *  and waits for that copy, so a failed one leaves the old block to the caller.
 *  A null stream copies on the host, as only host-visible blocks allocate without one. */
STRINGZILLA_INLINE void *sz_reallocate_cuda_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes, void *handle,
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
    else if ((status = sz_device_enter_cuda_(stream, &caller)) == sz_success_k) {
        status = sz_copy_cuda_(moved, pointer, sz_min_of_two(old_bytes, new_bytes), stream);
        if (status == sz_success_k && cudaStreamSynchronize(sz_stream_queue_cuda_(stream)) != cudaSuccess)
            status = sz_device_code_mismatch_k;
        sz_device_leave_cuda_(caller);
    }
    if (status != sz_success_k) {
        release(moved, new_bytes, handle, stream);
        return STRINGZILLA_NULL;
    }
    release(pointer, old_bytes, handle, stream);
    return moved;
}

STRINGZILLA_INLINE void *sz_reallocate_unified_cuda_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                     void *handle, sz_stream_t stream) {
    return sz_reallocate_cuda_(pointer, old_bytes, new_bytes, handle, stream, &sz_allocate_unified_cuda_,
                               &sz_free_unified_cuda_);
}

STRINGZILLA_INLINE void *sz_reallocate_device_cuda_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                    void *handle, sz_stream_t stream) {
    return sz_reallocate_cuda_(pointer, old_bytes, new_bytes, handle, stream, &sz_allocate_device_cuda_,
                               &sz_free_device_cuda_);
}

STRINGZILLA_INLINE void *sz_reallocate_pinned_cuda_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                    void *handle, sz_stream_t stream) {
    return sz_reallocate_cuda_(pointer, old_bytes, new_bytes, handle, stream, &sz_allocate_pinned_cuda_,
                               &sz_free_pinned_cuda_);
}

#pragma endregion Device Memory

#pragma region Launches

/** One attribute of the current device, or zero when unanswered. */
STRINGZILLA_INLINE sz_size_t sz_device_attribute_cuda_(enum cudaDeviceAttr attribute) {
    int device = 0, value = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess) return 0;
    return value > 0 ? (sz_size_t)value : 0;
}

/** Multiprocessors of the current device, or zero when the runtime will not say. */
STRINGZILLA_INLINE sz_size_t sz_device_multiprocessors_cuda_(void) {
    return sz_device_attribute_cuda_(cudaDevAttrMultiProcessorCount);
}

/** Threads one multiprocessor of the current device keeps resident, or zero. */
STRINGZILLA_INLINE sz_size_t sz_device_threads_per_multiprocessor_cuda_(void) {
    return sz_device_attribute_cuda_(cudaDevAttrMaxThreadsPerMultiProcessor);
}

/** Shared memory one block of the current device gets without opting in, or zero. */
STRINGZILLA_INLINE sz_size_t sz_device_shared_bytes_per_block_cuda_(void) {
    return sz_device_attribute_cuda_(cudaDevAttrMaxSharedMemoryPerBlock);
}

/** Free bytes of the current device's memory, or zero when the runtime will not say. */
STRINGZILLA_INLINE sz_size_t sz_device_free_bytes_cuda_(void) {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 0;
    return (sz_size_t)free_bytes;
}

/** Blocks of @p threads running @p kernel with @p shared_bytes of dynamic shared memory that one
 *  multiprocessor keeps resident, or zero. */
STRINGZILLA_INLINE sz_size_t sz_resident_blocks_cuda_(void const *kernel, sz_size_t threads, sz_size_t shared_bytes) {
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, (int)threads, shared_bytes) != cudaSuccess)
        return 0;
    return blocks > 0 ? (sz_size_t)blocks : 0;
}

/**
 *  @brief The block size of @p kernel landing the most resident warps per multiprocessor.
 *
 *  Register pressure and staged shared memory both move the residency ceiling, so the answer is the
 *  device's and the kernel's rather than a constant's. Powers of two from 64 up to @p ceiling are
 *  tried, ties go to the wider block, and @p fallback answers when the runtime will not.
 */
STRINGZILLA_INLINE sz_size_t sz_block_size_cuda_(void const *kernel, sz_size_t shared_bytes, sz_size_t ceiling,
                                                 sz_size_t fallback) {
    sz_size_t block_size = fallback, most_warps = 0, candidate;
    cudaFuncAttributes attributes;
    if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess) return fallback;
    if ((sz_size_t)attributes.maxThreadsPerBlock < ceiling) ceiling = (sz_size_t)attributes.maxThreadsPerBlock;
    for (candidate = 64; candidate <= ceiling; candidate *= 2) {
        sz_size_t const warps = sz_resident_blocks_cuda_(kernel, candidate, shared_bytes) * (candidate / 32);
        if (warps >= most_warps && warps != 0) most_warps = warps, block_size = candidate;
    }
    return block_size;
}

/** Launches @p kernel over @p grid blocks of @p block threads on @p stream, its arguments passed by
 *  address. The runtime's own error stays readable through @c cudaGetLastError. */
STRINGZILLA_INLINE sz_status_t sz_launch_cuda_(void const *kernel, dim3 grid, dim3 block, void **arguments,
                                               sz_size_t shared_bytes, sz_stream_t stream) {
    cudaStream_t const queue = sz_stream_queue_cuda_(stream);
    return cudaLaunchKernel(kernel, grid, block, arguments, shared_bytes, queue) == cudaSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Launches @p kernel like @ref sz_launch_cuda_, every block of @p grid resident at once, so blocks
 *  may wait on one another. */
STRINGZILLA_INLINE sz_status_t sz_launch_cooperative_cuda_(void const *kernel, dim3 grid, dim3 block, void **arguments,
                                                           sz_size_t shared_bytes, sz_stream_t stream) {
    cudaStream_t const queue = sz_stream_queue_cuda_(stream);
    return cudaLaunchCooperativeKernel(kernel, grid, block, arguments, shared_bytes, queue) == cudaSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Blocks one cluster spans on the tiers that launch clusters, the portable ceiling. */
enum { sz_cluster_blocks_cuda_k = 8 };

/** Clusters of @p cluster_blocks blocks of @p threads running @p kernel with @p shared_bytes of
 *  dynamic shared memory the current device keeps resident at once, or zero for none. */
STRINGZILLA_INLINE sz_size_t sz_resident_clusters_cuda_(void const *kernel, sz_size_t threads, sz_size_t shared_bytes,
                                                        sz_size_t cluster_blocks) {
    cudaLaunchConfig_t config;
    cudaLaunchAttribute attribute;
    int clusters = 0;
    config.gridDim = dim3((unsigned)cluster_blocks), config.blockDim = dim3((unsigned)threads);
    config.dynamicSmemBytes = shared_bytes, config.stream = 0;
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = (unsigned)cluster_blocks, attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    config.attrs = &attribute, config.numAttrs = 1;
    if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess) return 0;
    return clusters > 0 ? (sz_size_t)clusters : 0;
}

/** Launches @p kernel like @ref sz_launch_cuda_, in clusters of @c sz_cluster_blocks_cuda_k blocks
 *  along x, which the extent of @p grid is a multiple of. */
STRINGZILLA_INLINE sz_status_t sz_launch_clustered_cuda_(void const *kernel, dim3 grid, dim3 block, void **arguments,
                                                         sz_size_t shared_bytes, sz_stream_t stream) {
    cudaLaunchConfig_t config;
    cudaLaunchAttribute attribute;
    config.gridDim = grid, config.blockDim = block, config.dynamicSmemBytes = shared_bytes;
    config.stream = sz_stream_queue_cuda_(stream);
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = sz_cluster_blocks_cuda_k, attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    config.attrs = &attribute, config.numAttrs = 1;
    return cudaLaunchKernelExC(&config, kernel, arguments) == cudaSuccess ? sz_success_k : sz_device_code_mismatch_k;
}

/** Sets @p length bytes at device-reachable @p target to @p value, in order on @p stream. */
STRINGZILLA_INLINE sz_status_t sz_fill_cuda_(void *target, sz_size_t length, sz_u8_t value, sz_stream_t stream) {
    return cudaMemsetAsync(target, value, length, sz_stream_queue_cuda_(stream)) == cudaSuccess
               ? sz_success_k
               : sz_device_code_mismatch_k;
}

/** Copies the host side of @p tables into the stream's device memory, waiting for the copy so a
 *  verb on any stream of the device reads it whole. @c sz_free_device_cuda_ releases the copy. */
STRINGZILLA_INLINE sz_status_t sz_engine_mirror_cuda_(sz_engine_tables_t *tables, sz_stream_t stream) {
    sz_status_t status;
    tables->device = sz_allocate_device_cuda_(tables->bytes, STRINGZILLA_NULL, stream);
    if (!tables->device) return sz_bad_alloc_k;
    status = sz_copy_cuda_(tables->device, tables->host, tables->bytes, stream);
    if (status == sz_success_k && cudaStreamSynchronize(sz_stream_queue_cuda_(stream)) != cudaSuccess)
        status = sz_device_code_mismatch_k;
    if (status == sz_success_k) return status;
    sz_free_device_cuda_(tables->device, tables->bytes, STRINGZILLA_NULL, stream);
    tables->device = STRINGZILLA_NULL;
    return status;
}

/** Releases the record @p stream and its normalization tables, destroying its queue once
 *  the work on it completes unless the caller adopted it; a null stream is left alone. */
STRINGZILLA_INLINE void sz_stream_free_cuda_(sz_stream_t stream) {
    if (!stream) return;
    sz_stream_cuda_t_ *const record = (sz_stream_cuda_t_ *)stream;
    sz_allocator_t heap;
    int caller = 0;
    if (sz_device_enter_cuda_(stream, &caller) == sz_success_k) {
        if (record->utf8_normalize_tables) sz_unused_(cudaFree(record->utf8_normalize_tables));
        if (record->owned_queue) sz_unused_(cudaStreamDestroy(record->owned_queue));
        sz_device_leave_cuda_(caller);
    }
    if (sz_allocator_init_heap(&heap) != sz_success_k) return;
    heap.free(record, sizeof(sz_stream_cuda_t_), heap.handle, STRINGZILLA_NULL);
}

#pragma endregion Launches

#pragma region Devices

/** How many CUDA devices the runtime sees, or zero. */
STRINGZILLA_INLINE sz_size_t sz_count_devices_cuda_(void) {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? (sz_size_t)count : 0;
}

/** The capabilities CUDA device @p ordinal runs, by the runtime's own numbering: every tier from
 *  the baseline up to its compute capability's. */
STRINGZILLA_INLINE sz_status_t sz_capabilities_detected_cuda_(sz_size_t ordinal, sz_capability_t *capabilities) {
    int multiprocessors = 0, major = 0;
    *capabilities = 0;
    if (ordinal >= sz_count_devices_cuda_()) return sz_missing_gpu_k;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, (int)ordinal) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, (int)ordinal) != cudaSuccess)
        return sz_device_code_mismatch_k;
    if (multiprocessors <= 0) return sz_success_k;
    *capabilities = sz_cap_cuda_k;
    if (major >= 8) *capabilities |= sz_cap_ampere_k;
    if (major >= 9) *capabilities |= sz_cap_hopper_k;
    if (major >= 10) *capabilities |= sz_cap_blackwell_k;
    return sz_success_k;
}

/** Fills a record for @p queue on device @p device, which destroys @p owned_queue when freed. */
STRINGZILLA_INLINE sz_status_t sz_stream_fill_cuda_(cudaStream_t queue, int device, cudaStream_t owned_queue,
                                                    sz_stream_t *stream) {
    sz_allocator_t heap;
    sz_stream_cuda_t_ *record;
    if (sz_allocator_init_heap(&heap) != sz_success_k) return sz_bad_alloc_k;
    record = (sz_stream_cuda_t_ *)heap.allocate(sizeof(sz_stream_cuda_t_), heap.handle, STRINGZILLA_NULL);
    if (!record) return sz_bad_alloc_k;
    record->queue = queue, record->device = device;
    record->owned_queue = owned_queue, record->utf8_normalize_tables = STRINGZILLA_NULL;
    *stream = (sz_stream_t)record;
    return sz_success_k;
}

/** Creates a stream record on CUDA device @p ordinal, keeping the caller's current device. */
STRINGZILLA_INLINE sz_status_t sz_stream_init_cuda_(sz_size_t ordinal, sz_stream_t *stream) {
    int caller = 0;
    sz_status_t status = sz_success_k;
    cudaStream_t created = STRINGZILLA_NULL;
    *stream = STRINGZILLA_NULL;
    if (ordinal >= sz_count_devices_cuda_()) return sz_missing_gpu_k;
    if (cudaGetDevice(&caller) != cudaSuccess || cudaSetDevice((int)ordinal) != cudaSuccess) return sz_missing_gpu_k;
    if (cudaStreamCreate(&created) != cudaSuccess) status = sz_bad_alloc_k;
    if (status == sz_success_k) status = sz_stream_fill_cuda_(created, (int)ordinal, created, stream);
    if (status != sz_success_k && created) sz_unused_(cudaStreamDestroy(created));
    sz_device_leave_cuda_(caller);
    return status;
}

/** Wraps the caller's @c cudaStream_t @p vendor_stream of device @p ordinal in a record, null for
 *  that device's default queue. */
STRINGZILLA_INLINE sz_status_t sz_stream_adopt_cuda_(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    int caller = 0, device = 0;
    enum cudaStreamCaptureStatus capture;
    *stream = STRINGZILLA_NULL;
    if (ordinal >= sz_count_devices_cuda_()) return sz_missing_gpu_k;
    if (cudaGetDevice(&caller) != cudaSuccess || cudaSetDevice((int)ordinal) != cudaSuccess) return sz_missing_gpu_k;
    // A capturing queue records the upload of the record's tables, which verbs then read empty. The
    // default queue can't capture, but using it voids the captures of blocking ones.
    cudaError_t const queried = cudaStreamIsCapturing((cudaStream_t)vendor_stream, &capture);
    sz_bool_t const capturing = (sz_bool_t)(queried == cudaErrorStreamCaptureImplicit ||
                                            (queried == cudaSuccess && capture != cudaStreamCaptureStatusNone));
    sz_bool_t const reachable = (sz_bool_t)(!capturing && queried == cudaSuccess &&
                                            cudaStreamGetDevice((cudaStream_t)vendor_stream, &device) == cudaSuccess &&
                                            device == (int)ordinal);
    sz_device_leave_cuda_(caller);
    if (capturing) return sz_device_code_mismatch_k;
    if (!reachable) return sz_device_memory_mismatch_k;
    return sz_stream_fill_cuda_((cudaStream_t)vendor_stream, device, STRINGZILLA_NULL, stream);
}

#if (STRINGZILLA_HEADER_ONLY || STRINGZILLA_TARGET_CUDA) && \
    (STRINGZILLA_FAMILY_UTF8_NORMALIZE || STRINGZILLA_FAMILY_STRINGS)

/** Uploads every table the device lookups read into one block of the new record @p stream, one copy
 *  per table queued on it, so no verb allocates; a refusal frees the record and nulls @p stream. */
STRINGZILLA_INLINE sz_status_t sz_utf8_normalize_tables_upload_cuda_(sz_stream_t *stream) {
    sz_stream_cuda_t_ *const record = (sz_stream_cuda_t_ *)*stream;
    sz_utf8_normalize_table_copy_simt_t copies[10];
    sz_size_t const bytes = sz_utf8_normalize_tables_place_simt_(STRINGZILLA_NULL, STRINGZILLA_NULL, copies);
    void *block = STRINGZILLA_NULL;
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(*stream, &caller);
    if (status == sz_success_k) {
        // The record frees them with `cudaFree`, which waits for no block of `cudaMallocAsync`
        if (cudaMalloc(&block, bytes) != cudaSuccess) block = STRINGZILLA_NULL, status = sz_bad_alloc_k;
        // The sources are static tables living as long as the process,
        // so the queued copies may read them late.
        for (sz_size_t index = 0; index != 10 && status == sz_success_k; ++index)
            status = sz_copy_cuda_(sz_advance_bytes_(block, copies[index].offset), copies[index].source,
                                   copies[index].bytes, *stream);
        sz_device_leave_cuda_(caller);
    }
    record->utf8_normalize_tables = block;
    if (status == sz_success_k) return status;
    sz_stream_free_cuda_(*stream);
    *stream = STRINGZILLA_NULL;
    return status;
}
#else
STRINGZILLA_INLINE sz_status_t sz_utf8_normalize_tables_upload_cuda_(sz_stream_t *stream) {
    sz_unused_(stream);
    return sz_success_k;
}
#endif

#if STRINGZILLA_HEADER_ONLY
STRINGZILLA_API sz_status_t sz_stream_init_cuda(sz_size_t ordinal, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_init_cuda_(ordinal, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_cuda_(stream) : status;
}
STRINGZILLA_API sz_status_t sz_stream_adopt_cuda(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_adopt_cuda_(ordinal, vendor_stream, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_cuda_(stream) : status;
}
STRINGZILLA_API void sz_stream_free_cuda(sz_stream_t stream) { sz_stream_free_cuda_(stream); }
STRINGZILLA_API sz_status_t sz_stream_synchronize_cuda(sz_stream_t stream) {
    return sz_stream_synchronize_cuda_(stream);
}
#endif

#pragma endregion Devices

#pragma region Device Primitives

/** Lane <tt>lane - delta</tt>'s @p value, a lane's own below @p delta, with <tt>shfl.sync.up</tt> . */
STRINGZILLA_DEVICE sz_u32_t sz_shuffle_up_cuda_(sz_u32_t value, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, value, delta);
}

/** Lane <tt>lane + delta</tt>'s @p value, a lane's own past the last, with <tt>shfl.sync.down</tt> . */
STRINGZILLA_DEVICE int sz_shuffle_down_cuda_(int value, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, value, delta);
}

/** Lane @p lane 's @p value, with @c shfl.sync.idx . */
STRINGZILLA_DEVICE sz_u32_t sz_shuffle_index_cuda_(sz_u32_t value, unsigned lane) {
    return __shfl_sync(0xFFFFFFFFu, value, lane);
}

/** The members of this lane's aligned group of @p width lanes, @p width a power of two up to 32. */
STRINGZILLA_DEVICE unsigned sz_group_members_cuda_(unsigned width) {
    return width == 32 ? 0xFFFFFFFFu : ((1u << width) - 1u) << ((threadIdx.x & 31u) & ~(width - 1u));
}

/** Lane <tt>lane - delta</tt>'s @p value within this lane's aligned group of @p width lanes, a lane's own
 *  below @p delta, with @c shfl.sync.up ; groups may diverge from one another. */
STRINGZILLA_DEVICE sz_u32_t sz_group_shuffle_up_cuda_(sz_u32_t value, unsigned delta, unsigned width) {
    return __shfl_up_sync(sz_group_members_cuda_(width), value, delta, (int)width);
}

/** Lane @p lane 's @p value within this lane's aligned group of @p width lanes, with
 *  @c shfl.sync.idx ; groups may diverge from one another. */
STRINGZILLA_DEVICE sz_u32_t sz_group_shuffle_index_cuda_(sz_u32_t value, unsigned lane, unsigned width) {
    return __shfl_sync(sz_group_members_cuda_(width), value, (int)lane, (int)width);
}

/** Lane zero's @p value across the warp, with @c shfl.sync.idx . */
STRINGZILLA_DEVICE sz_u32_t sz_lanes_broadcast_cuda_(sz_u32_t value) { return __shfl_sync(0xFFFFFFFFu, value, 0); }

/** Whether @p predicate holds on any lane of the warp, with @c vote.sync.any . */
STRINGZILLA_DEVICE int sz_lanes_any_cuda_(int predicate) { return __any_sync(0xFFFFFFFFu, predicate) != 0; }

/** A bit per lane of the warp, set where @p predicate holds, with @c vote.sync.ballot . */
STRINGZILLA_DEVICE sz_u32_t sz_lanes_ballot_cuda_(int predicate) { return __ballot_sync(0xFFFFFFFFu, predicate); }

/** The lowest lane of the warp where @p predicate holds, or 32 where it holds on none, with
 *  @c vote.sync.ballot . */
STRINGZILLA_DEVICE unsigned sz_lanes_first_cuda_(int predicate) {
    sz_u32_t const ballot = __ballot_sync(0xFFFFFFFFu, predicate);
    return ballot ? (unsigned)sz_u32_ctz_simt_(ballot) : 32u;
}

/** The lanes of the warp below this one, from @c %lanemask_lt . */
STRINGZILLA_DEVICE sz_u32_t sz_lanes_lower_cuda_(void) {
    sz_u32_t lower;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lower));
    return lower;
}

/** How many lanes of the warp below this one @p predicate holds on, with @c vote.sync.ballot ,
 *  @c %lanemask_lt and @c popc . */
STRINGZILLA_DEVICE unsigned sz_lanes_below_cuda_(int predicate) {
    return (unsigned)sz_u32_popcount_simt_(__ballot_sync(0xFFFFFFFFu, predicate) & sz_lanes_lower_cuda_());
}

/** The sum of @p value over this lane and every lane below it in the warp, with
 *  @c shfl.sync.up . */
STRINGZILLA_DEVICE sz_u32_t sz_u32_lanes_prefix_sum_cuda_(sz_u32_t value) {
    unsigned const lane = threadIdx.x & 31u;
    for (unsigned delta = 1; delta != 32; delta <<= 1) {
        sz_u32_t const below = __shfl_up_sync(0xFFFFFFFFu, value, delta);
        if (lane >= delta) value += below;
    }
    return value;
}

/** @ref sz_u32_lanes_prefix_sum_cuda_ over 64-bit values, each step two @c shfl.sync.up . */
STRINGZILLA_DEVICE sz_u64_t sz_u64_lanes_prefix_sum_cuda_(sz_u64_t value) {
    unsigned const lane = threadIdx.x & 31u;
    for (unsigned delta = 1; delta != 32; delta <<= 1) {
        sz_u64_t const below = __shfl_up_sync(0xFFFFFFFFu, value, delta);
        if (lane >= delta) value += below;
    }
    return value;
}

/** The sum of @p value over the warp, in every lane, with two @c shfl.sync.bfly per step. */
STRINGZILLA_DEVICE sz_u64_t sz_u64_lanes_sum_cuda_(sz_u64_t value) {
    for (unsigned delta = 16; delta != 0; delta >>= 1) value += __shfl_xor_sync(0xFFFFFFFFu, value, delta);
    return value;
}

/** The least of @p value over this lane and every lane below it in the warp, with
 *  @c shfl.sync.up . */
STRINGZILLA_DEVICE sz_i32_t sz_i32_lanes_prefix_min_cuda_(sz_i32_t value) {
    unsigned const lane = threadIdx.x & 31u;
    for (unsigned delta = 1; delta != 32; delta <<= 1) {
        sz_i32_t const below = __shfl_up_sync(0xFFFFFFFFu, value, delta);
        if (lane >= delta && below < value) value = below;
    }
    return value;
}

/** Adds one to @p counter for this lane, returning the count before it, with one atomic per counter
 *  the converged lanes increment, the lanes on one counter found by @c match.any.sync and ranked
 *  below their lowest. */
STRINGZILLA_DEVICE sz_u32_t sz_u32_increment_cuda_(sz_u32_t *counter) {
    unsigned const peers = __match_any_sync(__activemask(), (unsigned long long)counter);
    unsigned const leader = (unsigned)sz_u32_ctz_simt_(peers);
    sz_u32_t first = 0;
    if ((threadIdx.x & 31u) == leader) first = atomicAdd(counter, (unsigned)sz_u32_popcount_simt_(peers));
    return __shfl_sync(peers, first, (int)leader) + (sz_u32_t)sz_u32_popcount_simt_(peers & sz_lanes_lower_cuda_());
}

/** Orders the warp's lanes and their memory at this point, with @c bar.warp.sync . */
STRINGZILLA_DEVICE void sz_group_sync_cuda_(void) { __syncwarp(0xFFFFFFFFu); }

/** @ref sz_block_scan_simt_ over the warps of a block of @p threads. */
STRINGZILLA_DEVICE sz_size_t sz_block_scan_cuda_(sz_size_t value, sz_size_t *shared, sz_size_t *total,
                                                 unsigned threads) {
    return sz_block_scan_simt_(value, shared, total, 32, threads, sz_u64_lanes_prefix_sum_cuda_);
}

/** @ref sz_block_scan_bounded_simt_ over the warps of a block of @p threads, @p shared taken as
 *  32-bit entries. */
STRINGZILLA_DEVICE sz_size_t sz_block_scan_bounded_cuda_(sz_size_t value, sz_size_t *shared, sz_size_t *total,
                                                         unsigned threads) {
    return sz_block_scan_bounded_simt_(value, (sz_u32_t *)shared, total, 32, threads, sz_u32_lanes_prefix_sum_cuda_);
}

/** @ref sz_block_sum_simt_ over the warps of a block of @p threads. */
STRINGZILLA_DEVICE sz_size_t sz_block_sum_cuda_(sz_size_t value, sz_size_t *shared, unsigned threads) {
    return sz_block_sum_simt_(value, shared, 32, threads, sz_u64_lanes_prefix_sum_cuda_);
}

/** @ref sz_chain_look_back_simt_ over the block's first warp. */
STRINGZILLA_DEVICE sz_size_t sz_chain_look_back_cuda_(sz_u64_t *states, sz_size_t ticket, sz_size_t total) {
    return sz_chain_look_back_simt_(states, ticket, total, sz_lanes_ballot_cuda_, sz_u64_lanes_prefix_sum_cuda_);
}

#pragma endregion Device Primitives

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_CUDA_CUH_
