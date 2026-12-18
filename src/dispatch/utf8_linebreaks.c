/**
 *  @file src/dispatch/utf8_linebreaks.c
 *  @author Ash Vardanian
 *  @date June 20, 2026
 *  @brief The UAX-14 line break capability list, dispatch point and finder.
 */
#include "stringzilla/utf8_linebreaks.h" // `sz_utf8_linebreaks_find_kernel`

#include "dispatch.h" // `sz_capability_kernels_t`

static sz_capability_kernels_t const *sz_utf8_linebreaks_capabilities(void) {
    enum {
        above_k = (sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
                   sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
                   sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2) *
                      !STRINGZILLA_MULTIVERSIONED |
                  sz_cap_cpus_end_k * !STRINGZILLA_FAMILY_UTF8_LINEBREAKS
    };
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        above_k & ~(sz_cap_serial_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_utf8_linebreaks_serial,
#if STRINGZILLA_TARGET_HASWELL
        above_k & ~(sz_cap_haswell_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_utf8_linebreaks_haswell,
#endif
#if STRINGZILLA_TARGET_ICELAKE
        above_k & ~(sz_cap_icelake_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_utf8_linebreaks_icelake,
#endif
#if STRINGZILLA_TARGET_NEON
        above_k & ~(sz_cap_neon_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_utf8_linebreaks_neon,
#endif
#if STRINGZILLA_TARGET_SVE2
        above_k & ~(sz_cap_sve2_k * 2 - 1) ? STRINGZILLA_NULL : (sz_kernel_punned_t)&sz_utf8_linebreaks_sve2,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_haswell_k * STRINGZILLA_TARGET_HASWELL |
             sz_cap_icelake_k * STRINGZILLA_TARGET_ICELAKE | sz_cap_neon_k * STRINGZILLA_TARGET_NEON |
             sz_cap_sve2_k * STRINGZILLA_TARGET_SVE2,
         cpu},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
        {0, sz_no_kernels_},
    };
    return STRINGZILLA_FAMILY_UTF8_LINEBREAKS ? lists : sz_left_out_kernels_;
}

STRINGZILLA_API sz_status_t sz_utf8_linebreaks_best(sz_cptr_t text, sz_size_t length, sz_size_t *lengths,
                                                    sz_size_t capacity, sz_size_t *count, sz_capability_t capabilities,
                                                    sz_stream_t stream) {
    sz_capability_kernels_t const *lists = sz_utf8_linebreaks_capabilities();
    sz_kernel_utf8_segmenter_t const kernel = (sz_kernel_utf8_segmenter_t)sz_kernel_pick_(capabilities, lists);
    return kernel ? kernel(text, length, lengths, capacity, count, stream) : sz_kernel_miss_(lists);
}

STRINGZILLA_API sz_status_t sz_utf8_linebreaks_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                           sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_capability_kernels_t const *lists = STRINGZILLA_NULL;
    switch (kind) {
    case sz_kernel_utf8_linebreaks_k: lists = sz_utf8_linebreaks_capabilities(); break;
    default: break;
    }
    *kernel = lists ? sz_kernel_pick_(capabilities, lists) : (sz_kernel_punned_t)STRINGZILLA_NULL;
    *capability = *kernel ? sz_capability_pick_(capabilities, lists) : 0;
    return *kernel ? sz_success_k : lists ? sz_kernel_miss_(lists) : sz_missing_kernel_k;
}
