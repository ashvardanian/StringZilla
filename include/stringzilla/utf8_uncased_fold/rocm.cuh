/**
 *  @file include/stringzilla/utf8_uncased_fold/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief ROCm host side of UTF-8 case folding: the kernel and the @c _rocm export, over the walk
 *      and the launch of <tt>utf8_uncased_fold/simt.cuh</tt>.
 *
 *  @sa include/stringzilla/utf8_uncased_fold/simt.cuh
 *  @sa include/stringzilla/utf8_uncased_fold/cuda.cuh
 */
#ifndef STRINGZILLA_UTF8_UNCASED_FOLD_ROCM_CUH_
#define STRINGZILLA_UTF8_UNCASED_FOLD_ROCM_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ROCM_

#include "stringzilla/rocm.cuh"                   // `sz_memory_accessible_rocm_`
#include "stringzilla/utf8_uncased_fold/simt.cuh" // `sz_utf8_uncased_fold_threads_simt_k`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_ROCM

#if STRINGZILLA_FAMILY_UTF8_UNCASED_FOLD
/** @ref sz_utf8_uncased_fold_tile_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_utf8_uncased_fold_threads_simt_k)
    sz_utf8_uncased_fold_rocm_kernel_(sz_u8_t const *source, sz_size_t length, sz_size_t tile_bytes, sz_size_t tiles,
                                      sz_u8_t *target, sz_size_t *target_length) {
    sz_utf8_uncased_fold_tile_simt_(source, length, tile_bytes, tiles, target, target_length, sz_block_scan_rocm_);
}

STRINGZILLA_API sz_status_t sz_utf8_uncased_fold_rocm(sz_cptr_t source, sz_size_t source_length, sz_ptr_t target,
                                                      sz_size_t *target_length, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_utf8_uncased_fold_launch_simt_(source, source_length, target, target_length,
                                               (void const *)sz_utf8_uncased_fold_rocm_kernel_,
                                               sz_memory_accessible_rocm_, sz_fill_rocm_, sz_launch_rocm_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_UTF8_UNCASED_FOLD

#endif // STRINGZILLA_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_UTF8_UNCASED_FOLD_ROCM_CUH_
