/**
 *  @file src/capabilities/cdna3.hip
 *  @author Ash Vardanian
 *  @date November 12, 2026
 *  @brief The @c cdna3 kernels and their exports, defined once for the library.
 */
#undef STRINGZILLA_TARGET_ROCM
#define STRINGZILLA_TARGET_ROCM 0
#undef STRINGZILLA_TARGET_CDNA4
#define STRINGZILLA_TARGET_CDNA4 0
#undef STRINGZILLA_TARGET_CDNA5
#define STRINGZILLA_TARGET_CDNA5 0
#include "stringzilla/levenshtein.h"  // `sz_levenshtein_engine_init_cdna3`
#include "stringzilla/ngrams.h"       // `sz_ngrams_engine_init_cdna3`
#include "stringzilla/substrings.h"   // `sz_substrings_engine_init_cdna3`
#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_init_cdna3`

#include "stringzilla/levenshtein/cdna3.cuh"  // `sz_levenshtein_engine_init_cdna3`
#include "stringzilla/ngrams/cdna3.cuh"       // `sz_ngrams_engine_init_cdna3`
#include "stringzilla/substrings/cdna3.cuh"   // `sz_substrings_engine_init_cdna3`
#include "stringzilla/subdocuments/cdna3.cuh" // `sz_subdocuments_engine_init_cdna3`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_cdna3_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_cdna3_k) sz_probe_cdna3_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_rocm asks the runtime to load. */
extern "C" void const *sz_probe_cdna3_(void) { return (void const *)&sz_probe_cdna3_kernel_; }
