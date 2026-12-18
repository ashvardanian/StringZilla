/**
 *  @file src/capabilities/ampere.cu
 *  @author Ash Vardanian
 *  @date November 14, 2026
 *  @brief The @c ampere kernels and their exports, defined once for the library.
 */
#undef STRINGZILLA_TARGET_CUDA
#define STRINGZILLA_TARGET_CUDA 0
#undef STRINGZILLA_TARGET_HOPPER
#define STRINGZILLA_TARGET_HOPPER 0
#undef STRINGZILLA_TARGET_BLACKWELL
#define STRINGZILLA_TARGET_BLACKWELL 0
#include "stringzilla/levenshtein.h"  // `sz_levenshtein_engine_init_ampere`
#include "stringzilla/ngrams.h"       // `sz_ngrams_engine_init_ampere`
#include "stringzilla/substrings.h"   // `sz_substrings_engine_init_ampere`
#include "stringzilla/regex.h"        // `sz_regex_engine_init_ampere`
#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_init_ampere`

#include "stringzilla/levenshtein/ampere.cuh"  // `sz_levenshtein_engine_init_ampere`
#include "stringzilla/ngrams/ampere.cuh"       // `sz_ngrams_engine_init_ampere`
#include "stringzilla/substrings/ampere.cuh"   // `sz_substrings_engine_init_ampere`
#include "stringzilla/regex/ampere.cuh"        // `sz_regex_engine_init_ampere`
#include "stringzilla/subdocuments/ampere.cuh" // `sz_subdocuments_engine_init_ampere`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_ampere_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_ampere_k) sz_probe_ampere_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *sz_probe_ampere_(void) { return (void const *)&sz_probe_ampere_kernel_; }
