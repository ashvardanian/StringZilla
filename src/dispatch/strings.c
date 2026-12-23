/**
 *  @file src/dispatch/strings.c
 *  @author Ash Vardanian
 *  @date January 16, 2024
 *  @brief Collection dispatch points, @c sz_strings_to_tape_best, @c sz_strings_to_rows_best,
 *      @c sz_strings_escape_best, @c sz_strings_unescape_best, @c sz_strings_lookup_best,
 *      @c sz_strings_normalize_best, @c sz_strings_split_best, @c sz_strings_split_lines_best and
 *      @c sz_strings_join_best, and their finder.
 */
#include "stringzilla/strings.h" // `sz_strings_find_kernel`

#include "dispatch.h" // `sz_capability_kernels_t`

/*  One list per verb: a null slot, then a kernel per capability bit, ascending by bit. */

static sz_capability_kernels_t const *sz_strings_to_tape_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
                   sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_neon,
#endif
#if STRINGZILLA_TARGET_SVE
        above_k & ~(sz_cap_sve_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_sve,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_v128,
#endif
#if STRINGZILLA_TARGET_V128RELAXED
        above_k & ~(sz_cap_v128relaxed_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_to_tape_v128relaxed,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_to_tape_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_tape_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_to_tape_cuda,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_to_tape_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_strings_to_tape_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
             sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX | sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA, cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_to_rows_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
                   sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_neon,
#endif
#if STRINGZILLA_TARGET_SVE
        above_k & ~(sz_cap_sve_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_sve,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_v128,
#endif
#if STRINGZILLA_TARGET_V128RELAXED
        above_k & ~(sz_cap_v128relaxed_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_to_rows_v128relaxed,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_to_rows_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_to_rows_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_to_rows_cuda,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_to_rows_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_strings_to_rows_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
             sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX | sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA, cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_escape_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
                   sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_neon,
#endif
#if STRINGZILLA_TARGET_SVE
        above_k & ~(sz_cap_sve_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_sve,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_v128,
#endif
#if STRINGZILLA_TARGET_V128RELAXED
        above_k & ~(sz_cap_v128relaxed_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_escape_v128relaxed,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_escape_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_escape_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_escape_cuda,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_escape_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_strings_escape_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
             sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX | sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA, cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_unescape_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
                   sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_neon,
#endif
#if STRINGZILLA_TARGET_SVE
        above_k & ~(sz_cap_sve_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_sve,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_v128,
#endif
#if STRINGZILLA_TARGET_V128RELAXED
        above_k & ~(sz_cap_v128relaxed_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_unescape_v128relaxed,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_unescape_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_unescape_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_unescape_cuda,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_unescape_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_strings_unescape_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
             sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX | sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA, cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_lookup_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
                   sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_neon,
#endif
#if STRINGZILLA_TARGET_SVE
        above_k & ~(sz_cap_sve_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_sve,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_v128,
#endif
#if STRINGZILLA_TARGET_V128RELAXED
        above_k & ~(sz_cap_v128relaxed_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_lookup_v128relaxed,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_lookup_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_lookup_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_lookup_cuda,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_lookup_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_strings_lookup_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
             sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX | sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA, cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_normalize_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
                   sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
                   sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX |
                   sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_neon,
#endif
#if STRINGZILLA_TARGET_SVE
        above_k & ~(sz_cap_sve_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_sve,
#endif
#if STRINGZILLA_TARGET_RVV
        above_k & ~(sz_cap_rvv_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_rvv,
#endif
#if STRINGZILLA_TARGET_V128
        above_k & ~(sz_cap_v128_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_v128,
#endif
#if STRINGZILLA_TARGET_V128RELAXED
        above_k & ~(sz_cap_v128relaxed_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_normalize_v128relaxed,
#endif
#if STRINGZILLA_TARGET_LOONGSONASX
        above_k & ~(sz_cap_loongsonasx_k * 2 - 1) ? STRINGZILLA_NULL
                                                  : (sz_kernel_punned_t)&sz_strings_normalize_loongsonasx,
#endif
#if STRINGZILLA_TARGET_POWERVSX
        above_k & ~(sz_cap_powervsx_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_normalize_powervsx,
#endif
    };
    enum {
        cuda_above_k = ((sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cuda[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_CUDA
        cuda_above_k & ~((sz_cap_cuda_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_normalize_cuda,
#endif
    };
    enum {
        rocm_above_k = ((sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                       sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const rocm[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_ROCM
        rocm_above_k & ~((sz_cap_rocm_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                        : (sz_kernel_punned_t)&sz_strings_normalize_rocm,
#endif
    };
    enum {
        metal_above_k = ((sz_cap_metal_k * STRINGZILLA_TARGET_METAL) * !STRINGZILLA_MULTIVERSIONED) >> 48 |
                        sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const metal[] = {
        STRINGZILLA_NULL,
#if STRINGZILLA_TARGET_METAL
        metal_above_k & ~((sz_cap_metal_k >> 48) * 2 - 1) ? STRINGZILLA_NULL
                                                          : (sz_kernel_punned_t)&sz_strings_normalize_metal,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve_k * STRINGZILLA_TARGET_SVE | sz_cap_rvv_k * STRINGZILLA_TARGET_RVV |
             sz_cap_v128_k * STRINGZILLA_TARGET_V128 | sz_cap_v128relaxed_k * STRINGZILLA_TARGET_V128RELAXED |
             sz_cap_loongsonasx_k * STRINGZILLA_TARGET_LOONGSONASX | sz_cap_powervsx_k * STRINGZILLA_TARGET_POWERVSX,
         cpu},
        {sz_cap_cuda_k * STRINGZILLA_TARGET_CUDA, cuda},
        {sz_cap_rocm_k * STRINGZILLA_TARGET_ROCM, rocm},
        {sz_cap_metal_k * STRINGZILLA_TARGET_METAL, metal},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_split_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE |
                   sz_cap_neon_k * STRINGZILLA_TARGET_NEON) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_split_serial,
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_split_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_split_neon,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON,
         cpu},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_split_lines_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE |
                   sz_cap_neon_k * STRINGZILLA_TARGET_NEON) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_split_lines_serial,
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_split_lines_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_split_lines_neon,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON,
         cpu},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

static sz_capability_kernels_t const *sz_strings_join_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE |
                   sz_cap_neon_k * STRINGZILLA_TARGET_NEON) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_STRINGS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_join_serial,
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_join_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_strings_join_neon,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON,
         cpu},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
    };
    return STRINGZILLA_FAMILY_STRINGS ? lists : sz_left_out_kernels_;
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                    sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_to_tape_capabilities();
    sz_kernel_strings_to_tape_t const kernel = (sz_kernel_strings_to_tape_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(strings, order, count, tape, workspace, workspace_bytes, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_to_rows_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_to_rows_capabilities();
    sz_kernel_strings_to_rows_t const kernel = (sz_kernel_strings_to_rows_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(strings, order, count, rows, longest, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_escape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                   sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_escape_capabilities();
    sz_kernel_strings_escape_t const kernel = (sz_kernel_strings_escape_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(strings, order, count, kind, tape, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes,
                                                     sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_unescape_capabilities();
    sz_kernel_strings_unescape_t const kernel = (sz_kernel_strings_unescape_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(strings, order, count, kind, tape, malformed_index, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                   sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_lookup_capabilities();
    sz_kernel_strings_lookup_t const kernel = (sz_kernel_strings_lookup_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(strings, order, count, lut, tape, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                      sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_normalize_capabilities();
    sz_kernel_strings_normalize_t const kernel = (sz_kernel_strings_normalize_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(strings, order, count, form, tape, workspace, workspace_bytes, stream)
                  : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_split_best(sz_cptr_t text, sz_size_t length, sz_byteset_t const *delimiters,
                                                  sz_split_kind_t kind, sz_allocator_t *allocator,
                                                  sz_strings_span_t *tape, sz_capability_t capabilities,
                                                  sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_split_capabilities();
    sz_kernel_strings_split_t const kernel = (sz_kernel_strings_split_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(text, length, delimiters, kind, allocator, tape, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_split_lines_best(sz_cptr_t text, sz_size_t length, sz_allocator_t *allocator,
                                                        sz_strings_span_t *tape, sz_capability_t capabilities,
                                                        sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_split_lines_capabilities();
    sz_kernel_strings_split_lines_t const kernel = (sz_kernel_strings_split_lines_t)sz_kernel_pick_(capabilities,
                                                                                                    lists);
    return kernel ? kernel(text, length, allocator, tape, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_join_best(sz_strings_view_t const *columns, sz_size_t columns_count,
                                                 sz_size_t rows, sz_string_view_t const *frames,
                                                 sz_string_view_t between, sz_ptr_t output, sz_size_t *length,
                                                 sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_join_capabilities();
    sz_kernel_strings_join_t const kernel = (sz_kernel_strings_join_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, columns_count, rows, frames, between, output, length, stream)
                  : sz_kernel_miss_(lists);
}

#if STRINGZILLA_FAMILY_STRINGS

/** The backend a verb of @p lists runs on for @p capabilities, as the sizing queries follow it. */
static sz_capability_t sz_strings_backend_(sz_capability_t capabilities, sz_capability_kernels_t const *lists) {
    return sz_kernel_pick_(capabilities, lists) ? sz_capability_pick_(capabilities, lists) : 0;
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_to_tape_capabilities();
    sz_capability_t const backend = sz_strings_backend_(capabilities, lists);
#if STRINGZILLA_TARGET_CUDA
    if (backend & sz_cap_cuda_k)
        return sz_strings_to_tape_workspace_cuda(count, bytes, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_ROCM
    if (backend & sz_cap_rocm_k)
        return sz_strings_to_tape_workspace_rocm(count, bytes, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_METAL
    if (backend & sz_cap_metal_k)
        return sz_strings_to_tape_workspace_metal(count, bytes, payload_capacity, workspace, stream);
#endif
    return backend ? sz_strings_to_tape_workspace_serial(count, bytes, payload_capacity, workspace, stream)
                   : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_best(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_lookup_capabilities();
    sz_capability_t const backend = sz_strings_backend_(capabilities, lists);
#if STRINGZILLA_TARGET_CUDA
    if (backend & sz_cap_cuda_k)
        return sz_strings_lookup_workspace_cuda(count, bytes, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_ROCM
    if (backend & sz_cap_rocm_k)
        return sz_strings_lookup_workspace_rocm(count, bytes, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_METAL
    if (backend & sz_cap_metal_k)
        return sz_strings_lookup_workspace_metal(count, bytes, payload_capacity, workspace, stream);
#endif
    return backend ? sz_strings_lookup_workspace_serial(count, bytes, payload_capacity, workspace, stream)
                   : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_escape_workspace_best(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_escape_capabilities();
    sz_capability_t const backend = sz_strings_backend_(capabilities, lists);
#if STRINGZILLA_TARGET_CUDA
    if (backend & sz_cap_cuda_k)
        return sz_strings_escape_workspace_cuda(count, bytes, kind, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_ROCM
    if (backend & sz_cap_rocm_k)
        return sz_strings_escape_workspace_rocm(count, bytes, kind, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_METAL
    if (backend & sz_cap_metal_k)
        return sz_strings_escape_workspace_metal(count, bytes, kind, payload_capacity, workspace, stream);
#endif
    return backend ? sz_strings_escape_workspace_serial(count, bytes, kind, payload_capacity, workspace, stream)
                   : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_unescape_capabilities();
    sz_capability_t const backend = sz_strings_backend_(capabilities, lists);
#if STRINGZILLA_TARGET_CUDA
    if (backend & sz_cap_cuda_k)
        return sz_strings_unescape_workspace_cuda(count, bytes, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_ROCM
    if (backend & sz_cap_rocm_k)
        return sz_strings_unescape_workspace_rocm(count, bytes, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_METAL
    if (backend & sz_cap_metal_k)
        return sz_strings_unescape_workspace_metal(count, bytes, payload_capacity, workspace, stream);
#endif
    return backend ? sz_strings_unescape_workspace_serial(count, bytes, payload_capacity, workspace, stream)
                   : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_best(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_capability_t capabilities, sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_strings_normalize_capabilities();
    sz_capability_t const backend = sz_strings_backend_(capabilities, lists);
#if STRINGZILLA_TARGET_CUDA
    if (backend & sz_cap_cuda_k)
        return sz_strings_normalize_workspace_cuda(count, bytes, form, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_ROCM
    if (backend & sz_cap_rocm_k)
        return sz_strings_normalize_workspace_rocm(count, bytes, form, payload_capacity, workspace, stream);
#endif
#if STRINGZILLA_TARGET_METAL
    if (backend & sz_cap_metal_k)
        return sz_strings_normalize_workspace_metal(count, bytes, form, payload_capacity, workspace, stream);
#endif
    return backend ? sz_strings_normalize_workspace_serial(count, bytes, form, payload_capacity, workspace, stream)
                   : sz_kernel_miss_(lists);
}

#else

/*  A build leaving the family out answers its sizing queries as its verbs, with no backend. */
STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(count), sz_unused_(bytes), sz_unused_(payload_capacity), sz_unused_(workspace), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_unsupported_k;
}

STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_best(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream) {
    return sz_strings_to_tape_workspace_best(count, bytes, payload_capacity, workspace, capabilities, stream);
}

STRINGZILLA_API sz_status_t sz_strings_escape_workspace_best(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(kind);
    return sz_strings_to_tape_workspace_best(count, bytes, payload_capacity, workspace, capabilities, stream);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_capability_t capabilities, sz_stream_t stream) {
    return sz_strings_to_tape_workspace_best(count, bytes, payload_capacity, workspace, capabilities, stream);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_best(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(form);
    return sz_strings_to_tape_workspace_best(count, bytes, payload_capacity, workspace, capabilities, stream);
}

#endif // STRINGZILLA_FAMILY_STRINGS

STRINGZILLA_API sz_status_t sz_strings_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                   sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_capability_kernels_t const *lists = STRINGZILLA_NULL;
    switch (kind) {
    case sz_kernel_strings_to_tape_k: lists = sz_strings_to_tape_capabilities(); break;
    case sz_kernel_strings_to_rows_k: lists = sz_strings_to_rows_capabilities(); break;
    case sz_kernel_strings_escape_k: lists = sz_strings_escape_capabilities(); break;
    case sz_kernel_strings_unescape_k: lists = sz_strings_unescape_capabilities(); break;
    case sz_kernel_strings_lookup_k: lists = sz_strings_lookup_capabilities(); break;
    case sz_kernel_strings_normalize_k: lists = sz_strings_normalize_capabilities(); break;
    case sz_kernel_strings_split_k: lists = sz_strings_split_capabilities(); break;
    case sz_kernel_strings_split_lines_k: lists = sz_strings_split_lines_capabilities(); break;
    case sz_kernel_strings_join_k: lists = sz_strings_join_capabilities(); break;
    default: break;
    }
    *kernel = lists ? sz_kernel_pick_(capabilities, lists) : (sz_kernel_punned_t)STRINGZILLA_NULL;
    *capability = *kernel ? sz_capability_pick_(capabilities, lists) : 0;
    return *kernel ? sz_success_k : lists ? sz_kernel_miss_(lists) : sz_missing_kernel_k;
}
