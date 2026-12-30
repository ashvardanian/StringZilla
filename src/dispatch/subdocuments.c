/**
 *  @file src/dispatch/subdocuments.c
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief The path query engine's dispatch points, their lists and finder.
 */
#include "stringzilla/subdocuments.h"        // `sz_subdocuments_find_kernel`
#include "stringzilla/subdocuments/serial.h" // `sz_subdocuments_engine_free_`

#include "dispatch.h" // `sz_capability_kernels_t`

/*  One list per verb: a null slot, then a kernel per capability bit, ascending by bit. Every list
 *  spans the same capabilities, so each verb has the kernel of the capability its init recorded. */

static sz_capability_kernels_t const *sz_subdocuments_engine_init_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
            !STRINGZILLA_MULTIVERSIONED |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL
                                             : (sz_kernel_punned_t)&sz_subdocuments_engine_init_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL
                                              : (sz_kernel_punned_t)&sz_subdocuments_engine_init_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL
                                              : (sz_kernel_punned_t)&sz_subdocuments_engine_init_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_engine_init_neon,
#endif
#if STRINGZILLA_TARGET_SVE2
        above_k & ~(sz_cap_sve2_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_engine_init_sve2,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_engine_init_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_engine_init_v128,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_subdocuments_engine_init_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL
                                               : (sz_kernel_punned_t)&sz_subdocuments_engine_init_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_engine_init_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_engine_init_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_engine_init_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
                         sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_engine_init_rocm,
#endif
#if STRINGZILLA_TARGET_CDNA3
        rocm_above_k & ~((sz_cap_cdna3_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_engine_init_cdna3,
#endif
#if STRINGZILLA_TARGET_CDNA4
        rocm_above_k & ~((sz_cap_cdna4_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_engine_init_cdna4,
#endif
#if STRINGZILLA_TARGET_CDNA5
        rocm_above_k & ~((sz_cap_cdna5_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_engine_init_cdna5,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_engine_init_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
             sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5,
         rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_SUBDOCUMENTS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_subdocuments_workspace_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
            !STRINGZILLA_MULTIVERSIONED |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_workspace_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL
                                              : (sz_kernel_punned_t)&sz_subdocuments_workspace_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL
                                              : (sz_kernel_punned_t)&sz_subdocuments_workspace_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_workspace_neon,
#endif
#if STRINGZILLA_TARGET_SVE2
        above_k & ~(sz_cap_sve2_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_workspace_sve2,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_workspace_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_workspace_v128,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_subdocuments_workspace_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL
                                               : (sz_kernel_punned_t)&sz_subdocuments_workspace_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_workspace_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_workspace_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_workspace_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
                         sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_workspace_rocm,
#endif
#if STRINGZILLA_TARGET_CDNA3
        rocm_above_k & ~((sz_cap_cdna3_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_workspace_cdna3,
#endif
#if STRINGZILLA_TARGET_CDNA4
        rocm_above_k & ~((sz_cap_cdna4_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_workspace_cdna4,
#endif
#if STRINGZILLA_TARGET_CDNA5
        rocm_above_k & ~((sz_cap_cdna5_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_workspace_cdna5,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_workspace_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
             sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5,
         rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_SUBDOCUMENTS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_subdocuments_contains_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
            !STRINGZILLA_MULTIVERSIONED |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_contains_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL
                                              : (sz_kernel_punned_t)&sz_subdocuments_contains_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL
                                              : (sz_kernel_punned_t)&sz_subdocuments_contains_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_contains_neon,
#endif
#if STRINGZILLA_TARGET_SVE2
        above_k & ~(sz_cap_sve2_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_contains_sve2,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_contains_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_contains_v128,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_subdocuments_contains_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL
                                               : (sz_kernel_punned_t)&sz_subdocuments_contains_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_contains_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_contains_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_contains_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
                         sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_contains_rocm,
#endif
#if STRINGZILLA_TARGET_CDNA3
        rocm_above_k & ~((sz_cap_cdna3_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_contains_cdna3,
#endif
#if STRINGZILLA_TARGET_CDNA4
        rocm_above_k & ~((sz_cap_cdna4_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_contains_cdna4,
#endif
#if STRINGZILLA_TARGET_CDNA5
        rocm_above_k & ~((sz_cap_cdna5_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_contains_cdna5,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_contains_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
             sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5,
         rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_SUBDOCUMENTS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_subdocuments_counts_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
            !STRINGZILLA_MULTIVERSIONED |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_neon,
#endif
#if STRINGZILLA_TARGET_SVE2
        above_k & ~(sz_cap_sve2_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_sve2,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_counts_v128,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_subdocuments_counts_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL
                                               : (sz_kernel_punned_t)&sz_subdocuments_counts_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_counts_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_counts_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_counts_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
                         sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_counts_rocm,
#endif
#if STRINGZILLA_TARGET_CDNA3
        rocm_above_k & ~((sz_cap_cdna3_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_counts_cdna3,
#endif
#if STRINGZILLA_TARGET_CDNA4
        rocm_above_k & ~((sz_cap_cdna4_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_counts_cdna4,
#endif
#if STRINGZILLA_TARGET_CDNA5
        rocm_above_k & ~((sz_cap_cdna5_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_counts_cdna5,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_counts_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
             sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5,
         rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_SUBDOCUMENTS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_subdocuments_search_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
            !STRINGZILLA_MULTIVERSIONED |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_neon,
#endif
#if STRINGZILLA_TARGET_SVE2
        above_k & ~(sz_cap_sve2_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_sve2,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_subdocuments_search_v128,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_subdocuments_search_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL
                                               : (sz_kernel_punned_t)&sz_subdocuments_search_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                         sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_search_cuda,
#endif
#if STRINGZILLA_TARGET_AMPERE
        cuda_above_k & ~((sz_cap_ampere_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_search_ampere,
#endif
#if STRINGZILLA_TARGET_HOPPER
        cuda_above_k & ~((sz_cap_hopper_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_search_hopper,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
                         sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5) *
                        !STRINGZILLA_MULTIVERSIONED) >>
            48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_subdocuments_search_rocm,
#endif
#if STRINGZILLA_TARGET_CDNA3
        rocm_above_k & ~((sz_cap_cdna3_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_search_cdna3,
#endif
#if STRINGZILLA_TARGET_CDNA4
        rocm_above_k & ~((sz_cap_cdna4_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_search_cdna4,
#endif
#if STRINGZILLA_TARGET_CDNA5
        rocm_above_k & ~((sz_cap_cdna5_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                         : (sz_kernel_punned_t)&sz_subdocuments_search_cdna5,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_SUBDOCUMENTS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_subdocuments_search_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2 | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
             sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
             sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER,
         cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM | sz_cap_cdna3_k * STRINGZILLA_TARGET_CDNA3 |
             sz_cap_cdna4_k * STRINGZILLA_TARGET_CDNA4 | sz_cap_cdna5_k * STRINGZILLA_TARGET_CDNA5,
         rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_SUBDOCUMENTS ? lists : sz_left_out_kernels_;
}

STRINGZILLA_API sz_status_t sz_subdocuments_engine_init(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *paths, sz_subdocuments_format_t format,
                                                        sz_subdocuments_options_t options, sz_size_t *malformed_index,
                                                        sz_allocator_t *allocator, sz_capability_t capabilities,
                                                        sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_subdocuments_engine_init_capabilities();
    sz_kernel_subdocuments_engine_init_t const kernel = (sz_kernel_subdocuments_engine_init_t)sz_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(engine, paths, format, options, malformed_index, allocator, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API void sz_subdocuments_engine_free(sz_subdocuments_engine_t *engine, sz_stream_t stream) {
    sz_engine_release_device_(&engine->tables, engine->capability, stream);
    sz_subdocuments_engine_free_(engine, stream);
}

STRINGZILLA_API sz_status_t sz_subdocuments_workspace(sz_subdocuments_engine_t const *engine, sz_size_t documents_count,
                                                      sz_size_t documents_bytes, sz_workspace_t *workspace,
                                                      sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_subdocuments_workspace_capabilities();
    sz_kernel_subdocuments_workspace_t const kernel = (sz_kernel_subdocuments_workspace_t)sz_kernel_pick_(
        engine->capability, lists);
    return kernel ? kernel(engine, documents_count, documents_bytes, workspace, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_subdocuments_contains(sz_subdocuments_engine_t const *engine,
                                                     sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                     sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_subdocuments_contains_capabilities();
    sz_kernel_subdocuments_contains_t const kernel = (sz_kernel_subdocuments_contains_t)sz_kernel_pick_(
        engine->capability, lists);
    return kernel ? kernel(engine, documents, contained, malformed_index, overflow, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_subdocuments_counts(sz_subdocuments_engine_t const *engine,
                                                   sz_strings_view_t const *documents, sz_size_t *counts,
                                                   sz_size_t counts_stride, sz_size_t *malformed_index,
                                                   sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                   sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_subdocuments_counts_capabilities();
    sz_kernel_subdocuments_counts_t const kernel = (sz_kernel_subdocuments_counts_t)sz_kernel_pick_(engine->capability,
                                                                                                    lists);
    return kernel ? kernel(engine, documents, counts, counts_stride, malformed_index, overflow, workspace,
                           workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_subdocuments_search(sz_subdocuments_engine_t const *engine,
                                                   sz_strings_view_t const *documents, sz_match_t *matches,
                                                   sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                   sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_subdocuments_search_capabilities();
    sz_kernel_subdocuments_search_t const kernel = (sz_kernel_subdocuments_search_t)sz_kernel_pick_(engine->capability,
                                                                                                    lists);
    return kernel ? kernel(engine, documents, matches, matches_capacity, matches_offsets, malformed_index, overflow,
                           workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_subdocuments_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                        sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_capability_kernels_t const *lists = STRINGZILLA_NULL;
    switch (kind) {
    case sz_kernel_subdocuments_engine_init_k: lists = sz_subdocuments_engine_init_capabilities(); break;
    case sz_kernel_subdocuments_contains_k: lists = sz_subdocuments_contains_capabilities(); break;
    case sz_kernel_subdocuments_counts_k: lists = sz_subdocuments_counts_capabilities(); break;
    case sz_kernel_subdocuments_search_k: lists = sz_subdocuments_search_capabilities(); break;
    case sz_kernel_subdocuments_workspace_k: lists = sz_subdocuments_workspace_capabilities(); break;
    default: break;
    }
    *kernel = lists ? sz_kernel_pick_(capabilities, lists) : (sz_kernel_punned_t)STRINGZILLA_NULL;
    *capability = *kernel ? sz_capability_pick_(capabilities, lists) : 0;
    return *kernel ? sz_success_k : lists ? sz_kernel_miss_(lists) : sz_missing_kernel_k;
}
