/**
 *  @file src/dispatch/regex.c
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief The regular expression engine's dispatch points, their lists and finder.
 */
#include "stringzilla/regex.h"        // `sz_regex_find_kernel`
#include "stringzilla/regex/serial.h" // `sz_regex_engine_free_`

#include "dispatch.h" // `sz_capability_kernels_t`

/*  One list per verb: a null slot, then a kernel per capability bit, ascending by bit. Every list
 *  spans the same capabilities, so each verb has the kernel of the capability its init recorded. */

static sz_capability_kernels_t const *sz_regex_engine_init_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_engine_init_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_engine_init_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_engine_init_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_engine_init_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_engine_init_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
                           48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_regex_engine_init_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_engine_init_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_engine_init_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_regex_engine_init_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_engine_init_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_regex_workspace_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
            !STRINGZILLA_MULTIVERSIONED |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_workspace_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_workspace_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_workspace_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_workspace_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_workspace_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_regex_workspace_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_workspace_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_workspace_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_regex_workspace_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_workspace_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_regex_contains_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_contains_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_contains_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_contains_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_contains_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_contains_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
                           48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_regex_contains_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_contains_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_contains_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_regex_contains_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_contains_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_regex_counts_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
                           48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_counts_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_counts_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_counts_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_counts_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_regex_find_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
                           48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_find_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_find_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_find_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_regex_replace_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
                           48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_replace_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_replace_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_replace_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_replace_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_regex_extract_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_neon,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
                           48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_extract_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_extract_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_regex_extract_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_REGEX
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_regex_extract_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_REGEX ? lists : sz_left_out_kernels_;
}

STRINGZILLA_API sz_status_t sz_regex_engine_init(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                 sz_case_sensitivity_t case_sensitivity, sz_size_t *malformed_index,
                                                 sz_size_t matches_budget, sz_capability_t capabilities,
                                                 sz_allocator_t *allocator, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_engine_init_capabilities();
    sz_kernel_regex_engine_init_t const kernel = (sz_kernel_regex_engine_init_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(engine, patterns, case_sensitivity, malformed_index, matches_budget, allocator, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API void sz_regex_engine_free(sz_regex_engine_t *engine, sz_stream_t stream) {
    sz_engine_release_device_(engine->memory_device, engine->memory_bytes, engine->capability, stream);
    sz_regex_engine_free_(engine, stream);
}

STRINGZILLA_API sz_status_t sz_regex_workspace(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                               sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                               sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_workspace_capabilities();
    sz_kernel_regex_workspace_t const kernel = (sz_kernel_regex_workspace_t)sz_kernel_pick_(engine->capability, lists);
    return kernel ? kernel(engine, haystacks_count, haystacks_bytes, workspace, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_regex_contains(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                              sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                              sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_contains_capabilities();
    sz_kernel_regex_contains_t const kernel = (sz_kernel_regex_contains_t)sz_kernel_pick_(engine->capability, lists);
    return kernel ? kernel(engine, haystacks, contained, overflow, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_regex_counts(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                            void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_counts_capabilities();
    sz_kernel_regex_counts_t const kernel = (sz_kernel_regex_counts_t)sz_kernel_pick_(engine->capability, lists);
    return kernel ? kernel(engine, haystacks, counts, counts_stride, overflow, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_regex_find(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                          sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                          sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                          sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_find_capabilities();
    sz_kernel_regex_find_t const kernel = (sz_kernel_regex_find_t)sz_kernel_pick_(engine->capability, lists);
    return kernel ? kernel(engine, haystacks, matches, matches_capacity, matches_offsets, overflow, workspace,
                           workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_regex_replace(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                             sz_strings_view_t const *replacements, sz_ptr_t target,
                                             sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                             void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_replace_capabilities();
    sz_kernel_regex_replace_t const kernel = (sz_kernel_regex_replace_t)sz_kernel_pick_(engine->capability, lists);
    return kernel ? kernel(engine, haystacks, replacements, target, target_capacity, offsets, overflow, workspace,
                           workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_regex_extract(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                             sz_size_t pattern_index, sz_match_t *groups, sz_size_t groups_capacity,
                                             sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                             sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_regex_extract_capabilities();
    sz_kernel_regex_extract_t const kernel = (sz_kernel_regex_extract_t)sz_kernel_pick_(engine->capability, lists);
    return kernel ? kernel(engine, haystacks, pattern_index, groups, groups_capacity, groups_offsets, overflow,
                           workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_regex_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                 sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_capability_kernels_t const *lists = STRINGZILLA_NULL;
    switch (kind) {
    case sz_kernel_regex_engine_init_k: lists = sz_regex_engine_init_capabilities(); break;
    case sz_kernel_regex_contains_k: lists = sz_regex_contains_capabilities(); break;
    case sz_kernel_regex_counts_k: lists = sz_regex_counts_capabilities(); break;
    case sz_kernel_regex_find_k: lists = sz_regex_find_capabilities(); break;
    case sz_kernel_regex_replace_k: lists = sz_regex_replace_capabilities(); break;
    case sz_kernel_regex_extract_k: lists = sz_regex_extract_capabilities(); break;
    case sz_kernel_regex_workspace_k: lists = sz_regex_workspace_capabilities(); break;
    default: break;
    }
    *kernel = lists ? sz_kernel_pick_(capabilities, lists) : (sz_kernel_punned_t)STRINGZILLA_NULL;
    *capability = *kernel ? sz_capability_pick_(capabilities, lists) : 0;
    return *kernel ? sz_success_k : lists ? sz_kernel_miss_(lists) : sz_missing_kernel_k;
}
