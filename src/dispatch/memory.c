/**
 *  @file src/dispatch/memory.c
 *  @author Ash Vardanian
 *  @date December 19, 2026
 *  @brief Allocators per capability group, @c sz_memory_copy_best, and CPU copy and stream join.
 */
#include "stringzilla/memory.h" // `sz_memory_copy_best`

#include "dispatch.h" // `sz_capability_group_of_`

STRINGZILLA_API sz_status_t sz_allocator_init_unified_best(sz_allocator_t *allocator, sz_capability_t capabilities) {
    switch (sz_capability_group_of_(capabilities)) {
    case sz_capability_group_cpu_k: return sz_allocator_init_heap(allocator);
    case sz_capability_group_cuda_k: return sz_allocator_init_unified_cuda(allocator);
    case sz_capability_group_rocm_k: return sz_allocator_init_unified_rocm(allocator);
    case sz_capability_group_metal_k: return sz_allocator_init_unified_metal(allocator);
    default: return sz_missing_gpu_k;
    }
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_best(sz_allocator_t *allocator, sz_capability_t capabilities) {
    switch (sz_capability_group_of_(capabilities)) {
    case sz_capability_group_cpu_k: return sz_allocator_init_heap(allocator);
    case sz_capability_group_cuda_k: return sz_allocator_init_device_cuda(allocator);
    case sz_capability_group_rocm_k: return sz_allocator_init_device_rocm(allocator);
    case sz_capability_group_metal_k: return sz_allocator_init_device_metal(allocator);
    default: return sz_missing_gpu_k;
    }
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_best(sz_allocator_t *allocator, sz_capability_t capabilities) {
    switch (sz_capability_group_of_(capabilities)) {
    case sz_capability_group_cpu_k: return sz_allocator_init_heap(allocator);
    case sz_capability_group_cuda_k: return sz_allocator_init_pinned_cuda(allocator);
    case sz_capability_group_rocm_k: return sz_allocator_init_pinned_rocm(allocator);
    case sz_capability_group_metal_k: return sz_allocator_init_pinned_metal(allocator);
    default: return sz_missing_gpu_k;
    }
}

STRINGZILLA_API sz_status_t sz_memory_copy_serial(void *target, void const *source, sz_size_t bytes,
                                                  sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (bytes) memcpy(target, source, bytes);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_stream_synchronize_serial(sz_stream_t stream) {
    return stream ? sz_device_memory_mismatch_k : sz_success_k;
}

STRINGZILLA_API sz_status_t sz_memory_copy_best(void *target, void const *source, sz_size_t bytes,
                                                sz_capability_t capabilities, sz_stream_t stream) {
    switch (sz_capability_group_of_(capabilities)) {
    case sz_capability_group_cpu_k: return sz_memory_copy_serial(target, source, bytes, stream);
    case sz_capability_group_cuda_k: return sz_memory_copy_cuda(target, source, bytes, stream);
    case sz_capability_group_rocm_k: return sz_memory_copy_rocm(target, source, bytes, stream);
    case sz_capability_group_metal_k: return sz_memory_copy_metal(target, source, bytes, stream);
    default: return sz_missing_gpu_k;
    }
}
