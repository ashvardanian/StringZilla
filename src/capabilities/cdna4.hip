/**
 *  @file src/capabilities/cdna4.hip
 *  @author Ash Vardanian
 *  @date November 12, 2026
 *  @brief The @c cdna4 kernels and their exports, defined once for the library.
 */
#undef STRINGZILLA_TARGET_ROCM
#define STRINGZILLA_TARGET_ROCM 0
#undef STRINGZILLA_TARGET_CDNA3
#define STRINGZILLA_TARGET_CDNA3 0
#undef STRINGZILLA_TARGET_CDNA5
#define STRINGZILLA_TARGET_CDNA5 0
#include "stringzilla/levenshtein.h"  // `sz_levenshtein_engine_init_cdna4`
#include "stringzilla/ngrams.h"       // `sz_ngrams_engine_init_cdna4`
#include "stringzilla/substrings.h"   // `sz_substrings_engine_init_cdna4`
#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_init_cdna4`

#include "stringzilla/levenshtein/cdna4.cuh"  // `sz_levenshtein_engine_init_cdna4`
#include "stringzilla/ngrams/cdna4.cuh"       // `sz_ngrams_engine_init_cdna4`
#include "stringzilla/substrings/cdna4.cuh"   // `sz_substrings_engine_init_cdna4`
#include "stringzilla/subdocuments/cdna4.cuh" // `sz_subdocuments_engine_init_cdna4`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_cdna4_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_cdna4_k) sz_probe_cdna4_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_rocm asks the runtime to load. */
extern "C" void const *sz_probe_cdna4_(void) { return (void const *)&sz_probe_cdna4_kernel_; }
