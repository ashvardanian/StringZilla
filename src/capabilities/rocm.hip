/**
 *  @file src/capabilities/rocm.hip
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief The @c rocm kernels and the ROCm device exports, defined once for the library.
 */
#include "stringzilla/rocm.cuh" // `sz_count_devices_rocm_`, `hipFuncGetAttributes`

/*  One kernel of each ROCm unit, which a device runs only where it loads it: this unit's own probe,
 *  defined below its kernels, and one from each tier unit. */
static void const *sz_probe_rocm_(void);
extern "C" void const *sz_probe_cdna3_(void);
extern "C" void const *sz_probe_cdna4_(void);
extern "C" void const *sz_probe_cdna5_(void);

/** Whether ROCm device @p ordinal loads @p kernel, as the runtime fails where no code object in the
 *  binary runs there. */
static sz_status_t sz_kernel_loads_rocm_(sz_size_t ordinal, void const *kernel, sz_bool_t *loads) {
    int previous = 0;
    hipFuncAttributes attributes;
    *loads = sz_false_k;
    if (ordinal >= sz_count_devices_rocm_()) return sz_missing_gpu_k;
    if (hipGetDevice(&previous) != hipSuccess || hipSetDevice((int)ordinal) != hipSuccess) {
        [[maybe_unused]] hipError_t const cleared = hipGetLastError();
        return sz_device_code_mismatch_k;
    }
    *loads = hipFuncGetAttributes(&attributes, kernel) == hipSuccess ? sz_true_k : sz_false_k;
    [[maybe_unused]] hipError_t const cleared = hipGetLastError(), restored = hipSetDevice(previous);
    return sz_success_k;
}

/*  Above the lines turning the tiers off for this unit's kernels, so the build's verdicts pick the
 *  tier units to ask about. */
STRINGZILLA_API sz_status_t sz_capabilities_compiled_rocm(sz_size_t ordinal, sz_capability_t *capabilities) {
    sz_bool_t loads;
    sz_status_t const status = sz_kernel_loads_rocm_(ordinal, sz_probe_rocm_(), &loads);
    *capabilities = sz_cap_rocm_k * loads;
    if (status != sz_success_k) return status;
#if STRINGZILLA_TARGET_CDNA3
    sz_unused_(sz_kernel_loads_rocm_(ordinal, sz_probe_cdna3_(), &loads));
    *capabilities |= sz_cap_cdna3_k * loads;
#endif
#if STRINGZILLA_TARGET_CDNA4
    sz_unused_(sz_kernel_loads_rocm_(ordinal, sz_probe_cdna4_(), &loads));
    *capabilities |= sz_cap_cdna4_k * loads;
#endif
#if STRINGZILLA_TARGET_CDNA5
    sz_unused_(sz_kernel_loads_rocm_(ordinal, sz_probe_cdna5_(), &loads));
    *capabilities |= sz_cap_cdna5_k * loads;
#endif
    return sz_success_k;
}

#undef STRINGZILLA_TARGET_CDNA3
#define STRINGZILLA_TARGET_CDNA3 0
#undef STRINGZILLA_TARGET_CDNA4
#define STRINGZILLA_TARGET_CDNA4 0
#undef STRINGZILLA_TARGET_CDNA5
#define STRINGZILLA_TARGET_CDNA5 0
#include "stringzilla/memory.h"            // `sz_memory_copy_rocm`
#include "stringzilla/strings.h"           // `sz_strings_to_tape_rocm`
#include "stringzilla/hash.h"              // `sz_sha256_multistate_update_rocm`
#include "stringzilla/levenshtein.h"       // `sz_levenshtein_engine_init_rocm`
#include "stringzilla/ngrams.h"            // `sz_ngrams_engine_init_rocm`
#include "stringzilla/substrings.h"        // `sz_substrings_engine_init_rocm`
#include "stringzilla/regex.h"             // `sz_regex_engine_init_rocm`
#include "stringzilla/subdocuments.h"      // `sz_subdocuments_engine_init_rocm`
#include "stringzilla/utf8_uncased_fold.h" // `sz_utf8_uncased_fold_rocm`
#include "stringzilla/utf8_normalize.h"    // `sz_utf8_normalize_rocm`

#include "stringzilla/hash/rocm.cuh"              // `sz_sha256_multistate_update_rocm`
#include "stringzilla/levenshtein/rocm.cuh"       // `sz_levenshtein_engine_init_rocm`
#include "stringzilla/ngrams/rocm.cuh"            // `sz_ngrams_engine_init_rocm`
#include "stringzilla/strings/rocm.cuh"           // `sz_strings_to_tape_rocm`
#include "stringzilla/substrings/rocm.cuh"        // `sz_substrings_engine_init_rocm`
#include "stringzilla/regex/rocm.cuh"             // `sz_regex_engine_init_rocm`
#include "stringzilla/subdocuments/rocm.cuh"      // `sz_subdocuments_engine_init_rocm`
#include "stringzilla/utf8_uncased_fold/rocm.cuh" // `sz_utf8_uncased_fold_rocm`
#include "stringzilla/utf8_normalize/rocm.cuh"    // `sz_utf8_normalize_rocm`

STRINGZILLA_API sz_status_t sz_count_devices_rocm(sz_size_t *count) {
    *count = sz_count_devices_rocm_();
    return *count ? sz_success_k : sz_missing_gpu_k;
}

STRINGZILLA_API sz_status_t sz_capabilities_detected_rocm(sz_size_t ordinal, sz_capability_t *capabilities) {
    return sz_capabilities_detected_rocm_(ordinal, capabilities);
}

STRINGZILLA_API sz_status_t sz_stream_init_rocm(sz_size_t ordinal, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_init_rocm_(ordinal, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_rocm_(stream) : status;
}

STRINGZILLA_API sz_status_t sz_stream_adopt_rocm(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    sz_status_t const status = sz_stream_adopt_rocm_(ordinal, vendor_stream, stream);
    return status == sz_success_k ? sz_utf8_normalize_tables_upload_rocm_(stream) : status;
}

STRINGZILLA_API void sz_stream_free_rocm(sz_stream_t stream) { sz_stream_free_rocm_(stream); }

STRINGZILLA_API sz_status_t sz_allocator_init_unified_rocm(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_unified_rocm_;
    allocator->reallocate = sz_reallocate_unified_rocm_;
    allocator->free = sz_free_unified_rocm_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_device_rocm(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_device_rocm_;
    allocator->reallocate = sz_reallocate_device_rocm_;
    allocator->free = sz_free_device_rocm_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_allocator_init_pinned_rocm(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_pinned_rocm_;
    allocator->reallocate = sz_reallocate_pinned_rocm_;
    allocator->free = sz_free_pinned_rocm_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_stream_synchronize_rocm(sz_stream_t stream) {
    return sz_stream_synchronize_rocm_(stream);
}

STRINGZILLA_API sz_status_t sz_memory_copy_rocm(void *target, void const *source, sz_size_t bytes, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    if (bytes) status = sz_copy_rocm_(target, source, bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_rocm_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_rocm_k) sz_probe_rocm_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_rocm asks the runtime to load. */
static void const *sz_probe_rocm_(void) { return (void const *)&sz_probe_rocm_kernel_; }
