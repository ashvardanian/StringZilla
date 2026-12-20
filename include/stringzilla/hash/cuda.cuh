/**
 *  @file include/stringzilla/hash/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief CUDA host side of multi-state SHA-256: the residency checks, the launches and the
 *      @c _cuda exports, over the kernels of <tt>hash/simt.cuh</tt>.
 *
 *  @sa include/stringzilla/hash/simt.cuh
 */
#ifndef STRINGZILLA_HASH_CUDA_CUH_
#define STRINGZILLA_HASH_CUDA_CUH_

#include "stringzilla/types.h" // `sz_status_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"      // `sz_memory_accessible_cuda_`
#include "stringzilla/hash/simt.cuh" // `sz_sha256_threads_per_block_simt_k`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_HASH

/** @ref sz_sha256_multistate_update_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_sha256_threads_per_block_simt_k)
    sz_sha256_multistate_update_cuda_kernel_(sz_sha256_state_t *states, sz_strings_view_t texts) {
    sz_sha256_multistate_update_simt_(states, texts);
}

/** @ref sz_sha256_multistate_digest_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_sha256_threads_per_block_simt_k)
    sz_sha256_multistate_digest_cuda_kernel_(sz_sha256_state_t const *states, sz_size_t count, sz_u8_t *digests) {
    sz_sha256_multistate_digest_simt_(states, count, digests);
}

STRINGZILLA_INLINE sz_status_t sz_sha256_multistate_update_cuda_(sz_sha256_state_t *states,
                                                                 sz_strings_view_t const *texts, sz_stream_t stream) {
    sz_strings_view_t launched_texts = *texts;
    if (!texts->count) return sz_success_k;
    if (!sz_strings_accessible_cuda_(texts) ||
        !sz_memory_accessible_cuda_(states, sz_size_saturating_mul(texts->count, sizeof(sz_sha256_state_t))))
        return sz_device_memory_mismatch_k;
    void *arguments[] = {&states, &launched_texts};
    dim3 const grid((unsigned)sz_size_divide_round_up(texts->count, sz_sha256_threads_per_block_simt_k));
    return sz_launch_cuda_((void const *)&sz_sha256_multistate_update_cuda_kernel_, grid,
                           dim3(sz_sha256_threads_per_block_simt_k), arguments, 0, stream);
}

STRINGZILLA_INLINE sz_status_t sz_sha256_multistate_digest_cuda_(sz_sha256_state_t const *states,
                                                                 sz_size_t states_count, sz_u8_t *digests,
                                                                 sz_stream_t stream) {
    if (!states_count) return sz_success_k;
    if (!sz_memory_accessible_cuda_(states, sz_size_saturating_mul(states_count, sizeof(sz_sha256_state_t))) ||
        !sz_memory_accessible_cuda_(digests, sz_size_saturating_mul(states_count, STRINGZILLA_SHA256_DIGEST_LENGTH)))
        return sz_device_memory_mismatch_k;
    void *arguments[] = {&states, &states_count, &digests};
    dim3 const grid((unsigned)sz_size_divide_round_up(states_count, sz_sha256_threads_per_block_simt_k));
    return sz_launch_cuda_((void const *)&sz_sha256_multistate_digest_cuda_kernel_, grid,
                           dim3(sz_sha256_threads_per_block_simt_k), arguments, 0, stream);
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_update_cuda(sz_sha256_state_t *states, sz_strings_view_t const *texts,
                                                             sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_sha256_multistate_update_cuda_(states, texts, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_digest_cuda(sz_sha256_state_t const *states, sz_size_t states_count,
                                                             sz_u8_t *digests, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_sha256_multistate_digest_cuda_(states, states_count, digests, stream);
    sz_device_leave_cuda_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_HASH_CUDA_CUH_
