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
#include "stringzilla/levenshtein.h"
#include "stringzilla/ngrams.h"
#include "stringzilla/substrings.h"
#include "stringzilla/regex.h"
#include "stringzilla/subdocuments.h"

#include "stringzilla/levenshtein/ampere.cuh"
#include "stringzilla/ngrams/ampere.cuh"
#include "stringzilla/substrings/ampere.cuh"
#include "stringzilla/regex/ampere.cuh"
#include "stringzilla/subdocuments/ampere.cuh"

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_ampere_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_ampere_k) sz_probe_ampere_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *sz_probe_ampere_(void) { return (void const *)&sz_probe_ampere_kernel_; }
