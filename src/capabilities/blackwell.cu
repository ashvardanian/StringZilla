/**
 *  @file src/capabilities/blackwell.cu
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief The @c blackwell kernels and their exports, defined once for the library.
 */
#undef STRINGZILLA_TARGET_CUDA
#define STRINGZILLA_TARGET_CUDA 0
#undef STRINGZILLA_TARGET_AMPERE
#define STRINGZILLA_TARGET_AMPERE 0
#undef STRINGZILLA_TARGET_HOPPER
#define STRINGZILLA_TARGET_HOPPER 0
#include "stringzilla/levenshtein.h" // `sz_levenshtein_engine_init_blackwell`
#include "stringzilla/ngrams.h"      // `sz_ngrams_engine_init_blackwell`

#include "stringzilla/levenshtein/blackwell.cuh" // `sz_levenshtein_engine_init_blackwell`
#include "stringzilla/ngrams/blackwell.cuh"      // `sz_ngrams_engine_init_blackwell`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_blackwell_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_blackwell_k) sz_probe_blackwell_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *sz_probe_blackwell_(void) { return (void const *)&sz_probe_blackwell_kernel_; }
