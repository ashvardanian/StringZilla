/**
 *  @file src/capabilities/cuda.cu
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief The @c cuda kernels and the CUDA device exports, defined once for the library.
 */
#include "stringzilla/cuda.cuh" // `sz_count_devices_cuda_`, `cudaFuncGetAttributes`

/*  One kernel of each CUDA unit, which a device runs only where it loads it: this unit's own probe,
 *  defined below its kernels, and one from each tier unit. */
static void const *sz_probe_cuda_(void);
extern "C" void const *sz_probe_ampere_(void);
extern "C" void const *sz_probe_hopper_(void);
extern "C" void const *sz_probe_blackwell_(void);

/** Whether CUDA device @p ordinal loads @p kernel, as the runtime fails where no code in the binary
 *  runs there. */
static sz_status_t sz_kernel_loads_cuda_(sz_size_t ordinal, void const *kernel, sz_bool_t *loads) {
    int previous = 0;
    cudaFuncAttributes attributes;
    *loads = sz_false_k;
    if (ordinal >= sz_count_devices_cuda_()) return sz_missing_gpu_k;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice((int)ordinal) != cudaSuccess) {
        cudaGetLastError();
        return sz_device_code_mismatch_k;
    }
    *loads = cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess ? sz_true_k : sz_false_k;
    cudaGetLastError();
    cudaSetDevice(previous);
    return sz_success_k;
}

/*  Above the lines turning the tiers off for this unit's kernels, so the build's verdicts pick the
 *  tier units to ask about. */
STRINGZILLA_API sz_status_t sz_capabilities_compiled_cuda(sz_size_t ordinal, sz_capability_t *capabilities) {
    sz_bool_t loads;
    sz_status_t const status = sz_kernel_loads_cuda_(ordinal, sz_probe_cuda_(), &loads);
    *capabilities = sz_cap_cuda_k * loads;
    if (status != sz_success_k) return status;
#if STRINGZILLA_TARGET_AMPERE
    sz_unused_(sz_kernel_loads_cuda_(ordinal, sz_probe_ampere_(), &loads));
    *capabilities |= sz_cap_ampere_k * loads;
#endif
#if STRINGZILLA_TARGET_HOPPER
    sz_unused_(sz_kernel_loads_cuda_(ordinal, sz_probe_hopper_(), &loads));
    *capabilities |= sz_cap_hopper_k * loads;
#endif
#if STRINGZILLA_TARGET_BLACKWELL
    sz_unused_(sz_kernel_loads_cuda_(ordinal, sz_probe_blackwell_(), &loads));
    *capabilities |= sz_cap_blackwell_k * loads;
#endif
    return sz_success_k;
}

#undef STRINGZILLA_TARGET_AMPERE
#define STRINGZILLA_TARGET_AMPERE 0
#undef STRINGZILLA_TARGET_HOPPER
#define STRINGZILLA_TARGET_HOPPER 0
#undef STRINGZILLA_TARGET_BLACKWELL
#define STRINGZILLA_TARGET_BLACKWELL 0
#include "stringzilla/memory.h"            // `sz_memory_copy_cuda`
#include "stringzilla/strings.h"           // `sz_strings_to_tape_cuda`
#include "stringzilla/hash.h"              // `sz_sha256_multistate_update_cuda`
#include "stringzilla/levenshtein.h"       // `sz_levenshtein_engine_init_cuda`
#include "stringzilla/ngrams.h"            // `sz_ngrams_engine_init_cuda`
#include "stringzilla/substrings.h"        // `sz_substrings_engine_init_cuda`
#include "stringzilla/regex.h"             // `sz_regex_engine_init_cuda`
#include "stringzilla/subdocuments.h"      // `sz_subdocuments_engine_init_cuda`
#include "stringzilla/utf8_uncased_fold.h" // `sz_utf8_uncased_fold_cuda`
#include "stringzilla/utf8_normalize.h"    // `sz_utf8_normalize_cuda`

#include "stringzilla/hash/cuda.cuh"              // `sz_sha256_multistate_update_cuda`
#include "stringzilla/levenshtein/cuda.cuh"       // `sz_levenshtein_engine_init_cuda`
#include "stringzilla/ngrams/cuda.cuh"            // `sz_ngrams_engine_init_cuda`
#include "stringzilla/strings/cuda.cuh"           // `sz_strings_to_tape_cuda`
#include "stringzilla/substrings/cuda.cuh"        // `sz_substrings_engine_init_cuda`
#include "stringzilla/regex/cuda.cuh"             // `sz_regex_engine_init_cuda`
#include "stringzilla/subdocuments/cuda.cuh"      // `sz_subdocuments_engine_init_cuda`
#include "stringzilla/utf8_uncased_fold/cuda.cuh" // `sz_utf8_uncased_fold_cuda`
#include "stringzilla/utf8_normalize/cuda.cuh"    // `sz_utf8_normalize_cuda`

STRINGZILLA_API sz_status_t sz_count_devices_cuda(sz_size_t *count) {
    *count = sz_count_devices_cuda_();
    return *count ? sz_success_k : sz_missing_gpu_k;
}

STRINGZILLA_API sz_status_t sz_capabilities_detected_cuda(sz_size_t ordinal, sz_capability_t *capabilities) {
    return sz_capabilities_detected_cuda_(ordinal, capabilities);
}

STRINGZILLA_API sz_status_t sz_stream_init_cuda(sz_size_t ordinal, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_init_cuda_(ordinal, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_cuda_(stream) : status;
}

STRINGZILLA_API sz_status_t sz_stream_adopt_cuda(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_adopt_cuda_(ordinal, vendor_stream, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_cuda_(stream) : status;
}

STRINGZILLA_API void sz_stream_free_cuda(sz_stream_t stream) { sz_stream_free_cuda_(stream); }

STRINGZILLA_API sz_status_t sz_allocator_init_unified_cuda(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_unified_cuda_;
    allocator->reallocate = sz_reallocate_unified_cuda_;
    allocator->free = sz_free_unified_cuda_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_cuda(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_device_cuda_;
    allocator->reallocate = sz_reallocate_device_cuda_;
    allocator->free = sz_free_device_cuda_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_cuda(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_pinned_cuda_;
    allocator->reallocate = sz_reallocate_pinned_cuda_;
    allocator->free = sz_free_pinned_cuda_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_stream_synchronize_cuda(sz_stream_t stream) {
    return sz_stream_synchronize_cuda_(stream);
}

STRINGZILLA_API sz_status_t sz_memory_copy_cuda(void *target, void const *source, sz_size_t bytes, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    if (bytes) status = sz_copy_cuda_(target, source, bytes, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_cuda_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_cuda_k) sz_probe_cuda_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_cuda asks the runtime to load. */
static void const *sz_probe_cuda_(void) { return (void const *)&sz_probe_cuda_kernel_; }
