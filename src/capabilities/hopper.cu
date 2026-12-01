/**
 *  @file src/capabilities/hopper.cu
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief The @c hopper kernels and their exports, defined once for the library.
 */
#undef STRINGZILLA_TARGET_CUDA
#define STRINGZILLA_TARGET_CUDA 0
#undef STRINGZILLA_TARGET_AMPERE
#define STRINGZILLA_TARGET_AMPERE 0
#undef STRINGZILLA_TARGET_BLACKWELL
#define STRINGZILLA_TARGET_BLACKWELL 0
#include "stringzilla/substrings.h"
#include "stringzilla/regex.h"
#include "stringzilla/subdocuments.h"

#include "stringzilla/substrings/hopper.cuh"
#include "stringzilla/regex/hopper.cuh"
#include "stringzilla/subdocuments/hopper.cuh"

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { sz_probe_threads_hopper_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(sz_probe_threads_hopper_k) sz_probe_hopper_kernel_(void) {}

/** The kernel @c sz_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *sz_probe_hopper_(void) { return (void const *)&sz_probe_hopper_kernel_; }
