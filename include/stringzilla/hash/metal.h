/**
 *  @file include/stringzilla/hash/metal.h
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Metal host side of multi-state SHA-256: the bindings, the launches and the @c _metal
 *      exports, over the kernels of <tt>hash/metal.metal</tt>.
 *
 *  States, texts and digests must come from a Metal allocator of this library on the stream's
 *  device, and texts must be a tape; anything else draws @c sz_device_memory_mismatch_k.
 *
 *  @sa include/stringzilla/hash/metal.metal, the kernels this embeds
 *  @sa include/stringzilla/hash/cuda.cuh, the CUDA sibling
 */
#ifndef STRINGZILLA_HASH_METAL_H_
#define STRINGZILLA_HASH_METAL_H_

#include "stringzilla/types.h" // `sz_status_t`

#if STRINGZILLA_ARCH_METAL_

#include "stringzilla/metal.h" // `sz_metal_call_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_METAL
#if STRINGZILLA_FAMILY_HASH

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

/** The MSL source of the SHA-256 kernels, compiled once per device behind the shared prelude. */
static char const sz_sha256_source_metal_[] = {
#embed "stringzilla/hash/metal.metal"
    , 0};
#pragma clang diagnostic pop

/** Threads per threadgroup; one per message, so occupancy is all a launch needs. */
enum { sz_sha256_threads_per_group_metal_k = 256 };

/** The launch record, as @c sz_sha256_arguments_metal_t in the kernels. */
typedef struct sz_sha256_arguments_metal_t {
    sz_u64_t count, layout;
} sz_sha256_arguments_metal_t;

/** Encodes kernel @p name over a thread per message of @p arguments, then closes @p call. */
STRINGZILLA_INLINE sz_status_t sz_sha256_launch_metal_(sz_metal_call_t *call, char const *name,
                                                       sz_metal_bound_t const *buffers, sz_size_t buffers_count,
                                                       sz_sha256_arguments_metal_t arguments) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_sha256_source_metal_, name);
    if (!pipeline) return sz_metal_commit_(call, sz_device_code_mismatch_k);
    sz_metal_size_t const threads = {sz_min_of_two(sz_metal_count_(pipeline, "maxTotalThreadsPerThreadgroup"),
                                                   (sz_size_t)sz_sha256_threads_per_group_metal_k),
                                     1, 1};
    sz_metal_size_t const groups = {sz_size_divide_round_up((sz_size_t)arguments.count, threads.width), 1, 1};
    sz_metal_enqueue_(call->encoder, pipeline, buffers, buffers_count, &arguments, sizeof(arguments), groups, threads);
    return sz_metal_commit_(call, sz_success_k);
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_update_metal(sz_sha256_state_t *states, sz_strings_view_t const *texts,
                                                              sz_stream_t stream) {
    sz_metal_call_t call;
    sz_status_t const status = sz_device_enter_metal_(stream, &call);
    if (status != sz_success_k || !texts->count) return sz_metal_commit_(&call, status);
    if (texts->layout == sz_strings_accessor_k) return sz_metal_commit_(&call, sz_device_memory_mismatch_k);

    // The states, then the texts' payload and offsets, in the kernel's order. The payload's length
    // sits in offsets a queued verb may still write, so only its start is checked.
    sz_metal_bound_t buffers[3] = {{STRINGZILLA_NULL, 0}};
    sz_cptr_t const data = sz_strings_view_data_(texts);
    if (!sz_metal_resolve_call_(&call, states, sz_size_saturating_mul(texts->count, sizeof(sz_sha256_state_t)),
                                &buffers[0]) ||
        (data && !sz_metal_resolve_call_(&call, data, 0, &buffers[1])) ||
        !sz_metal_resolve_call_(&call, sz_strings_view_offsets_block_(texts),
                                sz_strings_offsets_bytes_(texts->layout, texts->count), &buffers[2]))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_sha256_arguments_metal_t const arguments = {texts->count, (sz_u64_t)texts->layout};
    return sz_sha256_launch_metal_(&call, "sz_sha256_multistate_update_metal_kernel_", buffers, 3, arguments);
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_digest_metal(sz_sha256_state_t const *states, sz_size_t states_count,
                                                              sz_u8_t *digests, sz_stream_t stream) {
    sz_metal_call_t call;
    sz_status_t const status = sz_device_enter_metal_(stream, &call);
    if (status != sz_success_k || !states_count) return sz_metal_commit_(&call, status);
    sz_metal_bound_t buffers[2];
    if (!sz_metal_resolve_call_(&call, states, sz_size_saturating_mul(states_count, sizeof(sz_sha256_state_t)),
                                &buffers[0]) ||
        !sz_metal_resolve_call_(&call, digests, sz_size_saturating_mul(states_count, STRINGZILLA_SHA256_DIGEST_LENGTH),
                                &buffers[1]))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_sha256_arguments_metal_t const arguments = {states_count, 0};
    return sz_sha256_launch_metal_(&call, "sz_sha256_multistate_digest_metal_kernel_", buffers, 2, arguments);
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_HASH_METAL_H_
