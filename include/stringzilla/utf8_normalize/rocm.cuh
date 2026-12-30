/**
 *  @file include/stringzilla/utf8_normalize/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief ROCm host side of Unicode normalization: the stream's tables, the kernel, and the
 *      @c _rocm export, over the walk and the launch of <tt>utf8_normalize/simt.cuh</tt>.
 *
 *  @sa include/stringzilla/utf8_normalize/simt.cuh
 *  @sa include/stringzilla/utf8_normalize/cuda.cuh
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_ROCM_CUH_
#define STRINGZILLA_UTF8_NORMALIZE_ROCM_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ROCM_

#include "stringzilla/rocm.cuh"                // `sz_launch_rocm_`, `sz_stream_rocm_t_`
#include "stringzilla/utf8_normalize/simt.cuh" // `sz_utf8_normalize_threads_simt_k`, `sz_utf8_normalize_tables_simt_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_ROCM

#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

/** @ref sz_utf8_normalize_tile_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_utf8_normalize_threads_simt_k)
    sz_utf8_normalize_rocm_kernel_(sz_u8_t const *text, sz_size_t length, sz_normal_form_t form, sz_size_t tile_bytes,
                                   sz_size_t tiles, sz_u8_t *target, sz_size_t *target_length,
                                   sz_utf8_normalize_tables_simt_t tables) {
    sz_utf8_normalize_tile_simt_(&tables, text, length, form, tile_bytes, tiles, target, target_length,
                                 sz_block_scan_rocm_);
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#if STRINGZILLA_FAMILY_UTF8_NORMALIZE || STRINGZILLA_FAMILY_STRINGS

/** Points @p tables at the record @p stream 's copy of every table the device lookups read. */
STRINGZILLA_INLINE void sz_utf8_normalize_tables_rocm_(sz_stream_t stream, sz_utf8_normalize_tables_simt_t *tables) {
    sz_utf8_normalize_tables_place_simt_((char const *)((sz_stream_rocm_t_ const *)stream)->utf8_normalize_tables,
                                         tables, STRINGZILLA_NULL);
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE || STRINGZILLA_FAMILY_STRINGS

#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_rocm(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                   sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    int caller = 0;
    sz_utf8_normalize_tables_simt_t tables;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    sz_utf8_normalize_tables_rocm_(stream, &tables);
    status = sz_utf8_normalize_launch_simt_(source, source_length, form, target, target_length, tables,
                                            (void const *)sz_utf8_normalize_rocm_kernel_, sz_memory_accessible_rocm_,
                                            sz_fill_rocm_, sz_launch_rocm_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_UTF8_NORMALIZE_ROCM_CUH_
