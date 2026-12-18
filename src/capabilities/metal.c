/**
 *  @file src/capabilities/metal.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief The engines' @c metal kernels and the Metal runtime exports, defined once for the library.
 */
#include "stringzilla/strings.h"           // `sz_strings_to_tape_metal`
#include "stringzilla/levenshtein.h"       // `sz_levenshtein_engine_init_metal`
#include "stringzilla/ngrams.h"            // `sz_ngrams_engine_init_metal`
#include "stringzilla/substrings.h"        // `sz_substrings_engine_init_metal`
#include "stringzilla/regex.h"             // `sz_regex_engine_init_metal`
#include "stringzilla/subdocuments.h"      // `sz_subdocuments_engine_init_metal`
#include "stringzilla/utf8_norm.h"         // `sz_utf8_norm_metal`
#include "stringzilla/utf8_uncased_fold.h" // `sz_utf8_uncased_fold_metal`

#include "stringzilla/levenshtein/metal.h"       // `sz_levenshtein_engine_init_metal`
#include "stringzilla/ngrams/metal.h"            // `sz_ngrams_engine_init_metal`
#include "stringzilla/strings/metal.h"           // `sz_strings_to_tape_metal`
#include "stringzilla/substrings/metal.h"        // `sz_substrings_engine_init_metal`
#include "stringzilla/regex/metal.h"             // `sz_regex_engine_init_metal`
#include "stringzilla/subdocuments/metal.h"      // `sz_subdocuments_engine_init_metal`
#include "stringzilla/utf8_norm/metal.h"         // `sz_utf8_norm_metal`
#include "stringzilla/utf8_uncased_fold/metal.h" // `sz_utf8_uncased_fold_metal`

STRINGZILLA_API sz_metal_context_t *sz_metal_contexts_(os_unfair_lock_t *contexts_lock) {
    static sz_metal_context_t contexts[sz_metal_contexts_max_k];
    static os_unfair_lock lock;
    *contexts_lock = &lock;
    return contexts;
}

STRINGZILLA_API sz_status_t sz_count_devices_metal(sz_size_t *count) {
    *count = sz_metal_list_devices_();
    return *count ? sz_success_k : sz_missing_gpu_k;
}

STRINGZILLA_API sz_status_t sz_capabilities_detected_metal(sz_size_t ordinal, sz_capability_t *capabilities) {
    return sz_capabilities_detected_metal_(ordinal, capabilities);
}

/** Every listed device compiles the embedded source, so each holds the one Metal capability. */
STRINGZILLA_API sz_status_t sz_capabilities_compiled_metal(sz_size_t ordinal, sz_capability_t *capabilities) {
    *capabilities = 0;
    if (ordinal >= sz_metal_list_devices_()) return sz_missing_gpu_k;
    *capabilities = sz_cap_metal_k;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_stream_init_metal(sz_size_t ordinal, sz_stream_t *stream) {
    return sz_stream_init_metal_(ordinal, stream);
}

STRINGZILLA_API sz_status_t sz_stream_free_metal(sz_stream_t stream) { return sz_stream_free_metal_(stream); }

STRINGZILLA_API sz_status_t sz_allocator_init_unified_metal(sz_allocator_t *allocator) {
    return sz_allocator_init_unified_metal_(allocator);
}

STRINGZILLA_API sz_status_t sz_stream_synchronize_metal(sz_stream_t stream) {
    return sz_stream_synchronize_metal_(stream);
}
