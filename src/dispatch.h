/**
 *  @file src/dispatch.h
 *  @author Ash Vardanian
 *  @date January 16, 2024
 *  @brief The capability lists' shape and the kernel selection every dispatch unit shares.
 *
 *  The @c STRINGZILLA_TARGET_* verdicts come from the probes in <tt>CMakeLists.txt</tt>, which every
 *  binding builds through or links the output of. Builds that pass none get them from <tt>types.h</tt>,
 *  which reads the compiler flags.
 */
#ifndef STRINGZILLA_DISPATCH_H_
#define STRINGZILLA_DISPATCH_H_

#include <stringzilla/stringzilla.h> // `sz_kernel_punned_t`, `sz_capability_t`

#ifdef __cplusplus
extern "C" {
#endif

/** One capability group's kernels of one dispatch point: a null slot 0, then a kernel per bit of
 *  @c capabilities, ascending by bit. */
typedef struct sz_capability_kernels_t {
    sz_capability_t capabilities;
    sz_kernel_punned_t const *kernels;
} sz_capability_kernels_t;

/** The kernels of a group a dispatch point has none in: only the null slot 0. */
static sz_kernel_punned_t const sz_no_kernels_[1] = {STRINGZILLA_NULL};

/** The capability groups a binary may hold: its CPU's, and one per GPU vendor it was built for. */
typedef enum sz_capability_group_t {
    sz_capability_group_cpu_k,
    sz_capability_group_cuda_k,
    sz_capability_group_rocm_k,
    sz_capability_group_metal_k,
    sz_capability_groups_k,
} sz_capability_group_t;

/** The groups of a dispatch point this build leaves out: every one has only the null slot 0. */
static sz_capability_kernels_t const sz_left_out_kernels_[sz_capability_groups_k] = {
    {0, sz_no_kernels_}, {0, sz_no_kernels_}, {0, sz_no_kernels_}, {0, sz_no_kernels_}};

/** @c sz_unsupported_k for a dispatch point the build leaves out, else @c sz_missing_kernel_k. */
STRINGZILLA_INLINE sz_status_t sz_kernel_miss_(sz_capability_kernels_t const groups[sz_capability_groups_k]) {
    return groups == sz_left_out_kernels_ ? sz_unsupported_k : sz_missing_kernel_k;
}

/** Every bit of @p x at or below its highest set one, or zero. */
STRINGZILLA_CONSTEXPR sz_u64_t sz_u64_smear_down_(sz_u64_t x) {
    x |= x >> 1, x |= x >> 2, x |= x >> 4, x |= x >> 8, x |= x >> 16, x |= x >> 32;
    return x;
}

/** The capability group @p capabilities describes: each GPU vendor's bits sit above the CPU's. */
STRINGZILLA_CONSTEXPR sz_capability_group_t sz_capability_group_of_(sz_capability_t capabilities) {
    return (sz_capability_group_t)((capabilities >= sz_cap_cuda_k) + (capabilities >= sz_cap_rocm_k) +
                                   (capabilities >= sz_cap_metal_k));
}

/** What the CPU runs: serial until the library loads, then what it detects and this library
 *  compiled. A GPU mask comes from its own device's producer, so the picks clamp only CPU masks. */
extern sz_capability_t sz_capabilities_enabled_cpu_;

/** The best capability @p capabilities shares with its group's enabled kernels, or zero if none. */
STRINGZILLA_INLINE sz_capability_t sz_capability_pick_(sz_capability_t capabilities,
                                                       sz_capability_kernels_t const groups[sz_capability_groups_k]) {
    sz_capability_group_t const group_index = sz_capability_group_of_(capabilities);
    sz_capability_t const clamp = group_index ? ~(sz_capability_t)0 : sz_capabilities_enabled_cpu_;
    sz_u64_t const at_or_below = sz_u64_smear_down_(capabilities & groups[group_index].capabilities & clamp);
    return at_or_below ^ (at_or_below >> 1);
}

/** The kernel of the best capability @p capabilities shares with its group's enabled kernels. */
STRINGZILLA_INLINE sz_kernel_punned_t sz_kernel_pick_(sz_capability_t capabilities,
                                                      sz_capability_kernels_t const groups[sz_capability_groups_k]) {
    sz_capability_group_t const group_index = sz_capability_group_of_(capabilities);
    sz_capability_kernels_t const *group = &groups[group_index];
    sz_capability_t const clamp = group_index ? ~(sz_capability_t)0 : sz_capabilities_enabled_cpu_;
    sz_u64_t const at_or_below = sz_u64_smear_down_(capabilities & group->capabilities & clamp);
    return group->kernels[sz_u64_popcount(group->capabilities & at_or_below)];
}

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_DISPATCH_H_
