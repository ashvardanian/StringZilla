/**
 *  @file src/capabilities/cdna5.hip
 *  @author Ash Vardanian
 *  @date November 12, 2026
 *  @brief The @c cdna5 kernels and their exports, defined once for the library.
 */
#undef STRINGZILLA_TARGET_ROCM
#define STRINGZILLA_TARGET_ROCM 0
#undef STRINGZILLA_TARGET_CDNA3
#define STRINGZILLA_TARGET_CDNA3 0
#undef STRINGZILLA_TARGET_CDNA4
#define STRINGZILLA_TARGET_CDNA4 0
#include "stringzilla/levenshtein.h"
#include "stringzilla/ngrams.h"
#include "stringzilla/substrings.h"
#include "stringzilla/subdocuments.h"

#include "stringzilla/levenshtein/cdna5.cuh"
#include "stringzilla/ngrams/cdna5.cuh"
#include "stringzilla/substrings/cdna5.cuh"
#include "stringzilla/subdocuments/cdna5.cuh"

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_cdna5_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_cdna5_k) sz_probe_cdna5_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_rocm asks the runtime to load. */
extern "C" void const *sz_probe_cdna5_(void) { return (void const *)&sz_probe_cdna5_kernel_; }
