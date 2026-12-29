/**
 *  @file javascript/stringzilla-wasm.c
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief What @c stringzilla-wasm.ts needs of the headers beside the library's own exports.
 *
 *  JavaScript allocates every state itself, and only a C unit knows how large one is, so each has
 *  a function reporting its size. The rest are functions the headers inline, which leave no symbol
 *  to export. @c CMakeLists.txt lists every export of the module.
 */
#include "stringzilla/stringzilla.h" // `sz_*` types and functions
#include "tape.h"                    // `strings_from_tape`

sz_size_t sz_wasm_hash_state_bytes(void);
sz_size_t sz_wasm_sha256_state_bytes(void);
sz_size_t sz_wasm_utf8_uncased_needle_bytes(void);
sz_cptr_t sz_wasm_utf8_find_malformed(sz_cptr_t text, sz_size_t length);
sz_size_t sz_wasm_utf8_normalize_target_capacity(sz_size_t length, sz_normal_form_t form);
sz_size_t sz_wasm_levenshtein_engine_bytes(void);
sz_size_t sz_wasm_ngrams_engine_bytes(void);
sz_size_t sz_wasm_substrings_engine_bytes(void);
sz_size_t sz_wasm_regex_engine_bytes(void);
sz_size_t sz_wasm_subdocuments_engine_bytes(void);
sz_size_t sz_wasm_levenshtein_engine_tables(sz_levenshtein_engine_t const *engine, sz_capability_t *capability);
sz_size_t sz_wasm_ngrams_engine_tables(sz_ngrams_engine_t const *engine, sz_capability_t *capability);
sz_size_t sz_wasm_substrings_engine_tables(sz_substrings_engine_t const *engine, sz_capability_t *capability);
sz_size_t sz_wasm_regex_engine_tables(sz_regex_engine_t const *engine, sz_capability_t *capability);
sz_size_t sz_wasm_subdocuments_engine_tables(sz_subdocuments_engine_t const *engine, sz_capability_t *capability);
sz_size_t sz_wasm_strings_view_bytes(void);
sz_status_t sz_wasm_strings_from_tape(sz_strings_view_t *strings, sz_cptr_t bytes, sz_size_t length,
                                      void const *offsets, sz_size_t count, sz_bool_t is_large);
sz_size_t sz_wasm_strings_longest(sz_strings_view_t const *strings);
sz_size_t sz_wasm_workspace_bytes(void);
sz_size_t sz_wasm_workspace_fastest_bytes(sz_workspace_t const *workspace);
sz_status_t sz_wasm_substrings_bm25_scores(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                           sz_f32_t const *document_lengths, sz_f32_t term_frequency_saturation,
                                           sz_f32_t length_normalization, sz_f32_t average_document_length,
                                           sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
                                           void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

/** Bytes of a @c Hasher state. */
sz_size_t sz_wasm_hash_state_bytes(void) { return sizeof(sz_hash_state_t); }

/** Bytes of a @c Sha256 state. */
sz_size_t sz_wasm_sha256_state_bytes(void) { return sizeof(sz_sha256_state_t); }

/** Bytes of a @c Utf8UncasedNeedle, without the needle it points at. */
sz_size_t sz_wasm_utf8_uncased_needle_bytes(void) { return sizeof(sz_utf8_uncased_needle_t); }

/** The first malformed byte of @p text, or NULL when all of it is valid UTF-8. */
sz_cptr_t sz_wasm_utf8_find_malformed(sz_cptr_t text, sz_size_t length) { return sz_utf8_find_malformed(text, length); }

/** The most bytes @p length of UTF-8 take in the normal @p form. */
sz_size_t sz_wasm_utf8_normalize_target_capacity(sz_size_t length, sz_normal_form_t form) {
    return sz_utf8_normalize_target_capacity(length, form);
}

/** Bytes of a @c LevenshteinEngine, without the tables it points at. */
sz_size_t sz_wasm_levenshtein_engine_bytes(void) { return sizeof(sz_levenshtein_engine_t); }

/** Bytes of a @c NgramsEngine, without the tables it points at. */
sz_size_t sz_wasm_ngrams_engine_bytes(void) { return sizeof(sz_ngrams_engine_t); }

/** Bytes of a @c SubstringsEngine, without the tables it points at. */
sz_size_t sz_wasm_substrings_engine_bytes(void) { return sizeof(sz_substrings_engine_t); }

/** Bytes of a @c RegexEngine, without the tables it points at. */
sz_size_t sz_wasm_regex_engine_bytes(void) { return sizeof(sz_regex_engine_t); }

/** Bytes of a @c SubdocumentsEngine, without the tables it points at. */
sz_size_t sz_wasm_subdocuments_engine_bytes(void) { return sizeof(sz_subdocuments_engine_t); }

/** Bytes of the tables of @p engine, writing the @p capability it was prepared for. */
sz_size_t sz_wasm_levenshtein_engine_tables(sz_levenshtein_engine_t const *engine, sz_capability_t *capability) {
    *capability = engine->capability;
    return engine->tables.bytes;
}

/** Bytes of the tables of @p engine, writing the @p capability it was prepared for. */
sz_size_t sz_wasm_ngrams_engine_tables(sz_ngrams_engine_t const *engine, sz_capability_t *capability) {
    *capability = engine->capability;
    return engine->tables.bytes;
}

/** Bytes of the tables of @p engine, writing the @p capability it was prepared for. */
sz_size_t sz_wasm_substrings_engine_tables(sz_substrings_engine_t const *engine, sz_capability_t *capability) {
    *capability = engine->capability;
    return engine->tables.bytes;
}

/** Bytes of the tables of @p engine, writing the @p capability it was prepared for. */
sz_size_t sz_wasm_regex_engine_tables(sz_regex_engine_t const *engine, sz_capability_t *capability) {
    *capability = engine->capability;
    return engine->tables.bytes;
}

/** Bytes of the tables of @p engine, writing the @p capability it was prepared for. */
sz_size_t sz_wasm_subdocuments_engine_tables(sz_subdocuments_engine_t const *engine, sz_capability_t *capability) {
    *capability = engine->capability;
    return engine->tables.bytes + engine->regex.tables.bytes;
}

/** Bytes of the description of a collection of strings. */
sz_size_t sz_wasm_strings_view_bytes(void) { return sizeof(sz_strings_view_t); }

/** Describes the tape of a @c Strings, or refuses its offsets. */
sz_status_t sz_wasm_strings_from_tape(sz_strings_view_t *strings, sz_cptr_t bytes, sz_size_t length,
                                      void const *offsets, sz_size_t count, sz_bool_t is_large) {
    return strings_from_tape(strings, bytes, length, offsets, count, is_large);
}

/** Bytes of the longest text. */
sz_size_t sz_wasm_strings_longest(sz_strings_view_t const *strings) { return strings_longest(strings); }

/** Bytes of the record a workspace query writes. */
sz_size_t sz_wasm_workspace_bytes(void) { return sizeof(sz_workspace_t); }

/** The bytes of scratch a call runs fastest with. */
sz_size_t sz_wasm_workspace_fastest_bytes(sz_workspace_t const *workspace) { return workspace->device.fastest_bytes; }

/** @c sz_substrings_bm25_scores taking its parameters by value. */
sz_status_t sz_wasm_substrings_bm25_scores(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                           sz_f32_t const *document_lengths, sz_f32_t term_frequency_saturation,
                                           sz_f32_t length_normalization, sz_f32_t average_document_length,
                                           sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
                                           void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_substrings_bm25_t parameters;
    parameters.term_frequency_saturation = term_frequency_saturation;
    parameters.length_normalization = length_normalization;
    parameters.average_document_length = average_document_length;
    return sz_substrings_bm25_scores(engine, haystacks, document_lengths, &parameters, needle_weights, scores,
                                     scores_stride, workspace, workspace_bytes, stream);
}

/** An Emscripten executable needs one. */
int main(void) { return 0; }
