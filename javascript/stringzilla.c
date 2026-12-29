/**
 *  @file javascript/stringzilla.c
 *  @author Ash Vardanian
 *  @date September 18, 2023
 *  @brief JavaScript bindings for StringZilla.
 *
 *  @copyright Copyright (c) 2023
 *
 *  @see NodeJS docs: https://nodejs.org/api/n-api.html
 */
#include <stdio.h>  // `printf` for debug builds
#include <stdlib.h> // `malloc` to export strings into UTF-8
#include <string.h> // `memcpy`

#include <node_api.h> // `napi_*` functions

#include "stringzilla/stringzilla.h" // `sz_*` functions

#include "parallel.h" // `sz_parallel_*` verbs
#include "tape.h"     // `strings_from_tape`

/** Throws the @c sz_status_name of a failed @p status, coded @c ERR_MISSING_KERNEL when no kernel
 *  serves the call; returns whether it succeeded. */
static bool check_status(napi_env env, sz_status_t status) {
    if (status == sz_success_k) return true;
    napi_throw_error(env, status == sz_missing_kernel_k ? "ERR_MISSING_KERNEL" : NULL, sz_status_name(status));
    return false;
}

static void free_cleanup(napi_env env, void *data, void *hint) { free(data); }

/** Hands @p data to a new external Buffer that frees it, or frees it and throws, as a runtime with
 *  sandboxed pointers refuses external memory. */
static napi_value adopt_buffer(napi_env env, void *data, size_t length) {
    napi_value js_buffer;
    if (napi_create_external_buffer(env, length, data, free_cleanup, NULL, &js_buffer) == napi_ok) return js_buffer;
    free(data);
    napi_throw_error(env, NULL, "This runtime refuses external Buffers");
    return NULL;
}

/** Unwraps the native state from @p js_this, or throws and returns NULL for a foreign receiver. */
static void *unwrap_this(napi_env env, napi_value js_this) {
    void *native = NULL;
    if (napi_unwrap(env, js_this, &native) == napi_ok && native) return native;
    napi_throw_type_error(env, NULL, "Method called on an object that is not an instance of its class");
    return NULL;
}

/** Reads a BigInt or Number hash seed, treating @c undefined as 0, or throws and returns false. */
static bool seed_from_js(napi_env env, napi_value value, sz_u64_t *seed) {
    napi_valuetype type;
    bool lossless = false;
    double number = 0;
    if (napi_typeof(env, value, &type) != napi_ok) return false;
    if (type == napi_undefined) return true;
    if (type == napi_bigint && napi_get_value_bigint_uint64(env, value, seed, &lossless) == napi_ok && lossless)
        return true;
    // Range-check first: converting an out-of-range double to an integer is undefined behavior.
    if (type == napi_number && napi_get_value_double(env, value, &number) == napi_ok && number >= 0 &&
        number < 18446744073709551616.0 && number == (double)(sz_u64_t)number) {
        *seed = (sz_u64_t)number;
        return true;
    }
    napi_throw_range_error(env, NULL, "Seed must be a non-negative integer that fits in 64 bits");
    return false;
}

/** Reads a @c Utf8NormalForm constant, or throws. */
static bool form_from_js(napi_env env, napi_value value, sz_normal_form_t *form) {
    double number;
    if (napi_get_value_double(env, value, &number) == napi_ok && number >= 0 && number <= 3 &&
        number == (double)(int)number) {
        *form = (sz_normal_form_t)(int)number;
        return true;
    }
    napi_throw_range_error(env, NULL, "Expected a Utf8NormalForm: NFD, NFC, NFKD or NFKC");
    return false;
}

static napi_value makeFindResultObject(napi_env env, int64_t index, int64_t length) {
    napi_value js_obj, js_index, js_length;
    napi_create_object(env, &js_obj);
    napi_create_int64(env, index, &js_index);
    napi_create_int64(env, length, &js_length);

    napi_set_named_property(env, js_obj, "index", js_index);
    napi_set_named_property(env, js_obj, "length", js_length);

    return js_obj;
}

/** Reads the bytes of a @c Uint8Array, a @c Buffer included, without a copy, or throws. */
static bool bytes_from_js(napi_env env, napi_value value, sz_string_view_t *bytes) {
    napi_typedarray_type type;
    napi_value arraybuffer;
    void *start;
    bool is_typed = false, is_detached = false;
    if (napi_is_typedarray(env, value, &is_typed) != napi_ok || !is_typed ||
        napi_get_typedarray_info(env, value, &type, &bytes->length, &start, &arraybuffer, NULL) != napi_ok ||
        type != napi_uint8_array) {
        napi_throw_type_error(env, NULL, "Expected a Uint8Array");
        return false;
    }
    bytes->start = (sz_cptr_t)start;
    // A detached array reads as empty, which would search nothing instead of failing
    if (bytes->length || napi_is_detached_arraybuffer(env, arraybuffer, &is_detached) != napi_ok || !is_detached)
        return true;
    napi_throw_type_error(env, NULL, "The Uint8Array is detached from its memory");
    return false;
}

/** Reads both arguments as bytes, or throws. */
static bool read_two_buffers(napi_env env, napi_callback_info info, sz_string_view_t *first, sz_string_view_t *second) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);
    return bytes_from_js(env, args[0], first) && bytes_from_js(env, args[1], second);
}

/** The offset of @p found from @p start, or -1 when nothing was found. */
static napi_value offset_or_minus_one(napi_env env, sz_cptr_t start, sz_cptr_t found) {
    napi_value result;
    napi_create_int64(env, found ? (int64_t)(found - start) : -1, &result);
    return result;
}

napi_value findAPI(napi_env env, napi_callback_info info) {
    sz_string_view_t haystack, needle;
    if (!read_two_buffers(env, info, &haystack, &needle)) return NULL;
    // An empty needle matches at the start, even of an empty haystack without a pointer
    if (!needle.length) {
        napi_value js_result;
        napi_create_int64(env, 0, &js_result);
        return js_result;
    }
    sz_cptr_t found;
    if (!check_status(env, sz_find_best(haystack.start, haystack.length, needle.start, needle.length, &found,
                                        sz_cap_cpus_k, NULL)))
        return NULL;
    return offset_or_minus_one(env, haystack.start, found);
}

napi_value utf8UncasedFoldAPI(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t source;
    if (!bytes_from_js(env, args[0], &source)) return NULL;

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed(source.start, source.length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    // Worst-case expansion is 3x. See `sz_utf8_uncased_fold_best` docs.
    size_t capacity = source.length * 3;
    void *destination = capacity ? malloc(capacity) : NULL;
    if (capacity && !destination) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }

    sz_size_t out_length = 0;
    if (source.length &&
        !check_status(env, sz_utf8_uncased_fold_best(source.start, source.length, (sz_ptr_t)destination, &out_length,
                                                     sz_cap_cpus_k, NULL))) {
        free(destination);
        return NULL;
    }

    if (out_length == 0) {
        if (destination) free(destination);
        napi_value js_empty;
        void *unused;
        napi_create_buffer(env, 0, &unused, &js_empty);
        return js_empty;
    }

    // Shrink to the actual size without a second pass or a copy.
    void *shrunk = realloc(destination, (size_t)out_length);
    if (shrunk) destination = shrunk;

    return adopt_buffer(env, destination, (size_t)out_length);
}

napi_value utf8UncasedSearchAPI(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t haystack, needle;
    if (!bytes_from_js(env, args[0], &haystack) || !bytes_from_js(env, args[1], &needle)) return NULL;

    bool validate = false;
    if (argc > 2) { napi_get_value_bool(env, args[2], &validate); }
    if (validate && (sz_utf8_find_malformed(haystack.start, haystack.length) != STRINGZILLA_NULL_CHAR ||
                     sz_utf8_find_malformed(needle.start, needle.length) != STRINGZILLA_NULL_CHAR)) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    sz_utf8_uncased_needle_t prepared;
    sz_cptr_t match;
    sz_size_t match_length = 0;
    if (!check_status(env,
                      sz_utf8_uncased_needle_init_best(needle.start, needle.length, &prepared, sz_cap_cpus_k, NULL)) ||
        !check_status(env, sz_utf8_uncased_search_best(haystack.start, haystack.length, &prepared, &match,
                                                       &match_length, sz_cap_cpus_k, NULL)))
        return NULL;

    if (!match) return makeFindResultObject(env, -1, 0);
    return makeFindResultObject(env, (int64_t)(match - haystack.start), (int64_t)match_length);
}

/** Prepares a @c Utf8UncasedNeedle over its own copy of the needle bytes, stored right after the
 *  prepared struct, so later writes to the source bytes cannot reach it. */
napi_value utf8UncasedNeedleConstructor(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    sz_string_view_t needle;
    if (!bytes_from_js(env, args[0], &needle)) return NULL;

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed(needle.start, needle.length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Needle is not valid UTF-8");
        return NULL;
    }

    sz_utf8_uncased_needle_t *prepared = malloc(sizeof(*prepared) + needle.length);
    if (!prepared) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }
    sz_ptr_t const needle_copy = (sz_ptr_t)(prepared + 1);
    if (needle.length) memcpy(needle_copy, needle.start, needle.length);
    if (!check_status(env,
                      sz_utf8_uncased_needle_init_best(needle_copy, needle.length, prepared, sz_cap_cpus_k, NULL))) {
        free(prepared);
        return NULL;
    }

    napi_wrap(env, js_this, prepared, free_cleanup, NULL, NULL);
    return js_this;
}

napi_value utf8UncasedNeedleFindIn(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    sz_utf8_uncased_needle_t const *needle = unwrap_this(env, js_this);
    if (!needle) return NULL;

    sz_string_view_t haystack;
    if (!bytes_from_js(env, args[0], &haystack)) return NULL;

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed(haystack.start, haystack.length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Haystack is not valid UTF-8");
        return NULL;
    }

    sz_cptr_t match;
    sz_size_t match_length = 0;
    if (!check_status(env, sz_utf8_uncased_search_best(haystack.start, haystack.length, needle, &match, &match_length,
                                                       sz_cap_cpus_k, NULL)))
        return NULL;
    if (!match) return makeFindResultObject(env, -1, 0);
    return makeFindResultObject(env, (int64_t)(match - haystack.start), (int64_t)match_length);
}

napi_value utf8NormalizeAPI(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t source;
    if (!bytes_from_js(env, args[0], &source)) return NULL;

    sz_normal_form_t form;
    if (!form_from_js(env, args[1], &form)) return NULL;

    bool validate = false;
    if (argc > 2) { napi_get_value_bool(env, args[2], &validate); }
    if (validate && sz_utf8_find_malformed(source.start, source.length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    size_t const capacity = sz_utf8_normalize_target_capacity(source.length, form);
    if (capacity > (sz_size_t)STRINGZILLA_SSIZE_MAX) {
        napi_throw_range_error(env, NULL, "Normalization target capacity overflows");
        return NULL;
    }
    void *destination = capacity ? malloc(capacity) : NULL;
    if (capacity && !destination) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }

    sz_size_t out_length = 0;
    if (source.length &&
        !check_status(env, sz_utf8_normalize_best(source.start, source.length, form, (sz_ptr_t)destination, &out_length,
                                                  sz_cap_cpus_k, NULL))) {
        free(destination);
        return NULL;
    }

    if (out_length == 0) {
        if (destination) free(destination);
        napi_value js_empty;
        void *unused;
        napi_create_buffer(env, 0, &unused, &js_empty);
        return js_empty;
    }

    // Shrink to the actual size without a second pass or a copy.
    void *shrunk = realloc(destination, (size_t)out_length);
    if (shrunk) destination = shrunk;

    return adopt_buffer(env, destination, (size_t)out_length);
}

napi_value utf8FindDenormalizedAPI(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t source;
    if (!bytes_from_js(env, args[0], &source)) return NULL;

    sz_normal_form_t form;
    if (!form_from_js(env, args[1], &form)) return NULL;

    sz_cptr_t violation;
    if (!check_status(
            env, sz_utf8_find_denormalized_best(source.start, source.length, form, &violation, sz_cap_cpus_k, NULL)))
        return NULL;

    return offset_or_minus_one(env, source.start, violation);
}

/** The dispatch point a segmenter class carries, like @c sz_utf8_wordbreaks_best. */
typedef sz_status_t (*utf8_segmenter_best_t)(sz_cptr_t, sz_size_t, sz_size_t *, sz_size_t, sz_size_t *, sz_capability_t,
                                             sz_stream_t);

/** A segmenter over a @c Uint8Array it keeps alive, yielding @c subarray views of it; the
 *  segments tile the text, so the next one always starts at @c cursor. */
typedef struct {
    napi_ref text_ref;
    sz_size_t text_length;
    sz_size_t cursor;
    utf8_segmenter_best_t kernel;
    sz_size_t batch_lengths[sz_iterators_default_steps_k];
    sz_size_t batch_count;
    sz_size_t batch_index;
} utf8_segments_t;

static void utf8_segments_cleanup(napi_env env, void *data, void *hint) {
    utf8_segments_t *segments = (utf8_segments_t *)data;
    napi_delete_reference(env, segments->text_ref);
    free(segments);
}

napi_value utf8SegmentsConstructor(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_value js_this;
    void *kernel;
    napi_get_cb_info(env, info, &argc, args, &js_this, &kernel);

    sz_string_view_t text;
    if (!bytes_from_js(env, args[0], &text)) return NULL;

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed(text.start, text.length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    utf8_segments_t *segments = (utf8_segments_t *)malloc(sizeof(*segments));
    if (!segments) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }
    segments->text_length = text.length;
    segments->cursor = 0;
    segments->kernel = (utf8_segmenter_best_t)kernel;
    segments->batch_count = 0;
    segments->batch_index = 0;
    napi_create_reference(env, args[0], 1, &segments->text_ref);

    napi_wrap(env, js_this, segments, utf8_segments_cleanup, NULL, NULL);
    return js_this;
}

/** Returns the next segment as an iterator result, <tt>{done, value}</tt>, with a @c subarray view. */
napi_value utf8SegmentsNext(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    utf8_segments_t *segments = unwrap_this(env, js_this);
    if (!segments) return NULL;

    napi_value js_result, js_done, js_text;
    napi_create_object(env, &js_result);
    napi_get_reference_value(env, segments->text_ref, &js_text);
    if (segments->cursor == segments->text_length) {
        napi_get_boolean(env, true, &js_done);
        napi_set_named_property(env, js_result, "done", js_done);
        return js_result;
    }
    // Read anew, as its memory may have been transferred away since the last segment
    sz_string_view_t text;
    if (!bytes_from_js(env, js_text, &text)) return NULL;
    if (text.length != segments->text_length) {
        napi_throw_type_error(env, NULL, "The text was resized while it was iterated");
        return NULL;
    }
    if (segments->batch_index == segments->batch_count) {
        sz_size_t count = 0;
        if (!check_status(env, segments->kernel(text.start + segments->cursor, segments->text_length - segments->cursor,
                                                segments->batch_lengths, sz_iterators_default_steps_k, &count,
                                                sz_cap_cpus_k, NULL)))
            return NULL;
        segments->batch_count = count;
        segments->batch_index = 0;
    }

    napi_value js_subarray, js_bounds[2], js_value;
    napi_create_double(env, (double)segments->cursor, &js_bounds[0]);
    segments->cursor += segments->batch_lengths[segments->batch_index++];
    napi_create_double(env, (double)segments->cursor, &js_bounds[1]);
    napi_get_named_property(env, js_text, "subarray", &js_subarray);
    if (napi_call_function(env, js_text, js_subarray, 2, js_bounds, &js_value) != napi_ok) return NULL;
    napi_get_boolean(env, false, &js_done);
    napi_set_named_property(env, js_result, "done", js_done);
    napi_set_named_property(env, js_result, "value", js_value);
    return js_result;
}

/** Returns @c this, making every segmenter its own iterable. */
static napi_value returnThis(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);
    return js_this;
}

napi_value countAPI(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t haystack, needle;
    if (!bytes_from_js(env, args[0], &haystack) || !bytes_from_js(env, args[1], &needle)) return NULL;

    bool overlap = false;
    if (argc > 2) { napi_get_value_bool(env, args[2], &overlap); }

    // An empty needle matches at every offset, the end included.
    size_t count = needle.length ? 0 : haystack.length + 1;
    sz_size_t const stride = overlap ? 1 : needle.length;
    while (needle.length && haystack.length) {
        sz_cptr_t match;
        if (!check_status(env, sz_find_best(haystack.start, haystack.length, needle.start, needle.length, &match,
                                            sz_cap_cpus_k, NULL)))
            return NULL;
        if (!match) break;
        ++count;
        sz_size_t const skipped = (sz_size_t)(match - haystack.start) + stride;
        haystack.start += skipped;
        haystack.length -= skipped;
    }

    napi_value js_count;
    napi_create_int64(env, (int64_t)count, &js_count);
    return js_count;
}

napi_value hashAPI(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    // Get optional seed parameter (default to 0)
    sz_u64_t seed = 0;
    if (argc > 1 && !seed_from_js(env, args[1], &seed)) return NULL;

    // Compute hash using StringZilla
    sz_u64_t hash_result;
    if (!check_status(env, sz_hash_best(bytes.start, bytes.length, seed, &hash_result, sz_cap_cpus_k, NULL)))
        return NULL;

    // Convert result to JavaScript BigInt
    napi_value js_result;
    napi_create_bigint_uint64(env, hash_result, &js_result);

    return js_result;
}

typedef struct {
    sz_hash_state_t state;

    /** Kept for @c reset. */
    sz_u64_t seed;
} hasher_t;

napi_value hasherConstructor(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    sz_u64_t seed = 0;
    if (argc > 0 && !seed_from_js(env, args[0], &seed)) return NULL;

    hasher_t *hasher = malloc(sizeof(hasher_t));
    if (!hasher) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }
    hasher->seed = seed;
    if (!check_status(env, sz_hash_state_init_best(&hasher->state, seed, sz_cap_cpus_k, NULL))) {
        free(hasher);
        return NULL;
    }
    napi_wrap(env, js_this, hasher, free_cleanup, NULL, NULL);

    return js_this;
}

napi_value hasherUpdate(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    hasher_t *hasher = unwrap_this(env, js_this);
    if (!hasher) return NULL;

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    if (!check_status(env, sz_hash_state_update_best(&hasher->state, bytes.start, bytes.length, sz_cap_cpus_k, NULL)))
        return NULL;
    return js_this;
}

napi_value hasherDigest(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    hasher_t *hasher = unwrap_this(env, js_this);
    if (!hasher) return NULL;

    sz_u64_t hash;
    if (!check_status(env, sz_hash_state_digest_best(&hasher->state, &hash, sz_cap_cpus_k, NULL))) return NULL;
    napi_value js_result;
    napi_create_bigint_uint64(env, hash, &js_result);

    return js_result;
}

napi_value hasherReset(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    hasher_t *hasher = unwrap_this(env, js_this);
    if (!hasher) return NULL;

    if (!check_status(env, sz_hash_state_init_best(&hasher->state, hasher->seed, sz_cap_cpus_k, NULL))) return NULL;
    return js_this;
}

napi_value sha256API(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    // Compute SHA-256 using StringZilla
    sz_u8_t digest[32];
    sz_sha256_state_t state;
    if (!check_status(env, sz_sha256_state_init_best(&state, sz_cap_cpus_k, NULL)) ||
        !check_status(env, sz_sha256_state_update_best(&state, bytes.start, bytes.length, sz_cap_cpus_k, NULL)) ||
        !check_status(env, sz_sha256_state_digest_best(&state, digest, sz_cap_cpus_k, NULL)))
        return NULL;

    // Convert result to JavaScript Buffer
    napi_value js_result;
    void *result_data;
    napi_create_buffer_copy(env, 32, digest, &result_data, &js_result);

    return js_result;
}

napi_value sha256HasherConstructor(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    sz_sha256_state_t *state = malloc(sizeof(sz_sha256_state_t));
    if (!state) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }
    if (!check_status(env, sz_sha256_state_init_best(state, sz_cap_cpus_k, NULL))) {
        free(state);
        return NULL;
    }
    napi_wrap(env, js_this, state, free_cleanup, NULL, NULL);

    return js_this;
}

napi_value sha256HasherUpdate(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    sz_sha256_state_t *state = unwrap_this(env, js_this);
    if (!state) return NULL;

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    if (!check_status(env, sz_sha256_state_update_best(state, bytes.start, bytes.length, sz_cap_cpus_k, NULL)))
        return NULL;
    return js_this;
}

napi_value sha256HasherDigest(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    sz_sha256_state_t *state = unwrap_this(env, js_this);
    if (!state) return NULL;

    sz_u8_t digest[32];
    if (!check_status(env, sz_sha256_state_digest_best(state, digest, sz_cap_cpus_k, NULL))) return NULL;

    // Convert result to JavaScript Buffer
    napi_value js_result;
    void *result_data;
    napi_create_buffer_copy(env, 32, digest, &result_data, &js_result);

    return js_result;
}

napi_value sha256HasherHexdigest(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    sz_sha256_state_t *state = unwrap_this(env, js_this);
    if (!state) return NULL;

    sz_u8_t digest[32];
    if (!check_status(env, sz_sha256_state_digest_best(state, digest, sz_cap_cpus_k, NULL))) return NULL;

    // Convert to hex string
    char hex[65];
    for (int i = 0; i < 32; i++) { sprintf(&hex[i * 2], "%02x", digest[i]); }
    hex[64] = '\0';

    napi_value js_result;
    napi_create_string_utf8(env, hex, 64, &js_result);

    return js_result;
}

napi_value sha256HasherReset(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    sz_sha256_state_t *state = unwrap_this(env, js_this);
    if (!state) return NULL;

    if (!check_status(env, sz_sha256_state_init_best(state, sz_cap_cpus_k, NULL))) return NULL;
    return js_this;
}

napi_value findLastAPI(napi_env env, napi_callback_info info) {
    sz_string_view_t haystack, needle;
    if (!read_two_buffers(env, info, &haystack, &needle)) return NULL;
    // An empty needle matches at the end, even of an empty haystack without a pointer
    if (!needle.length) {
        napi_value js_result;
        napi_create_int64(env, (int64_t)haystack.length, &js_result);
        return js_result;
    }
    sz_cptr_t found;
    if (!check_status(env, sz_rfind_best(haystack.start, haystack.length, needle.start, needle.length, &found,
                                         sz_cap_cpus_k, NULL)))
        return NULL;
    return offset_or_minus_one(env, haystack.start, found);
}

typedef sz_status_t (*find_byte_kernel_t)(sz_cptr_t, sz_size_t, sz_cptr_t, sz_cptr_t *, sz_capability_t, sz_stream_t);
typedef sz_status_t (*find_byteset_kernel_t)(sz_cptr_t, sz_size_t, sz_byteset_t const *, sz_cptr_t *, sz_capability_t,
                                             sz_stream_t);

/** Finds the byte of the second argument in the bytes of the first with @p find. */
static napi_value find_byte(napi_env env, napi_callback_info info, find_byte_kernel_t find) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);
    sz_string_view_t haystack;
    double value;
    if (!bytes_from_js(env, args[0], &haystack)) return NULL;
    if (napi_get_value_double(env, args[1], &value) != napi_ok || !(value >= 0 && value <= 255) ||
        value != (double)(int)value) {
        napi_throw_range_error(env, NULL, "Expected a byte from 0 to 255");
        return NULL;
    }
    char const byte = (char)(sz_u8_t)value;
    sz_cptr_t found;
    if (!check_status(env, find(haystack.start, haystack.length, &byte, &found, sz_cap_cpus_k, NULL))) return NULL;
    return offset_or_minus_one(env, haystack.start, found);
}

/** Finds any byte of the second argument in the first with @p find. */
static napi_value find_byte_from(napi_env env, napi_callback_info info, find_byteset_kernel_t find) {
    sz_string_view_t haystack, allowed;
    if (!read_two_buffers(env, info, &haystack, &allowed)) return NULL;
    sz_byteset_t byteset;
    sz_byteset_init(&byteset);
    for (size_t i = 0; i < allowed.length; i++) sz_byteset_add(&byteset, allowed.start[i]);
    sz_cptr_t found;
    if (!check_status(env, find(haystack.start, haystack.length, &byteset, &found, sz_cap_cpus_k, NULL))) return NULL;
    return offset_or_minus_one(env, haystack.start, found);
}

napi_value findByteAPI(napi_env env, napi_callback_info info) { return find_byte(env, info, sz_find_byte_best); }

napi_value findLastByteAPI(napi_env env, napi_callback_info info) { return find_byte(env, info, sz_rfind_byte_best); }

napi_value findByteFromAPI(napi_env env, napi_callback_info info) {
    return find_byte_from(env, info, sz_find_byteset_best);
}

napi_value findLastByteFromAPI(napi_env env, napi_callback_info info) {
    return find_byte_from(env, info, sz_rfind_byteset_best);
}

napi_value equalAPI(napi_env env, napi_callback_info info) {
    sz_string_view_t first, second;
    if (!read_two_buffers(env, info, &first, &second)) return NULL;
    sz_bool_t equal = first.length == second.length ? sz_true_k : sz_false_k;
    if (equal && first.length &&
        !check_status(env, sz_equal_best(first.start, second.start, first.length, &equal, sz_cap_cpus_k, NULL)))
        return NULL;
    napi_value js_result;
    napi_get_boolean(env, equal, &js_result);
    return js_result;
}

napi_value compareAPI(napi_env env, napi_callback_info info) {
    sz_string_view_t first, second;
    if (!read_two_buffers(env, info, &first, &second)) return NULL;
    sz_ordering_t order;
    if (!check_status(
            env, sz_order_best(first.start, first.length, second.start, second.length, &order, sz_cap_cpus_k, NULL)))
        return NULL;
    napi_value js_result;
    napi_create_int32(env, order, &js_result);
    return js_result;
}

napi_value byteSumAPI(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    // Compute byte sum using sz_bytesum_best
    sz_u64_t sum;
    if (!check_status(env, sz_bytesum_best(bytes.start, bytes.length, &sum, sz_cap_cpus_k, NULL))) return NULL;

    napi_value js_result;
    napi_create_int64(env, (int64_t)sum, &js_result);

    return js_result;
}

napi_value utf8CountAPI(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    // Count the UTF-8 codepoints using `sz_utf8_count_best`
    sz_size_t codepoints;
    if (!check_status(env, sz_utf8_count_best(bytes.start, bytes.length, &codepoints, sz_cap_cpus_k, NULL)))
        return NULL;

    napi_value js_result;
    napi_create_int64(env, (int64_t)codepoints, &js_result);

    return js_result;
}

napi_value utf8SeekAPI(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_string_view_t bytes;
    if (!bytes_from_js(env, args[0], &bytes)) return NULL;

    // Past the last integer a double holds exactly, no text has that many codepoints
    double codepoint_index;
    if (napi_get_value_double(env, args[1], &codepoint_index) != napi_ok || !(codepoint_index >= 0) ||
        codepoint_index > 9007199254740991.0 || codepoint_index != (double)(int64_t)codepoint_index) {
        napi_throw_range_error(env, NULL, "Codepoint index must be a non-negative integer");
        return NULL;
    }

    // Resolve the codepoint index to a byte offset, or -1 when the text is too short
    sz_cptr_t start = bytes.start;
    sz_cptr_t found;
    if (!check_status(env,
                      sz_utf8_seek_best(start, bytes.length, (sz_size_t)codepoint_index, &found, sz_cap_cpus_k, NULL)))
        return NULL;

    return offset_or_minus_one(env, start, found);
}

/** Device kinds, numbered as the JavaScript @c Device passes them. */
enum { device_cpu_k, device_cuda_k, device_rocm_k, device_metal_k };

/** Reads the @p count leading arguments of a @c Device call: a kind, then an ordinal. */
static bool read_device_arguments(napi_env env, napi_callback_info info, size_t count, uint32_t *kind,
                                  uint32_t *ordinal) {
    size_t argc = 2;
    napi_value args[2];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < count ||
        napi_get_value_uint32(env, args[0], kind) != napi_ok ||
        (count == 2 && napi_get_value_uint32(env, args[1], ordinal) != napi_ok)) {
        napi_throw_type_error(env, NULL, "Expected a device kind, then an ordinal");
        return false;
    }
    return true;
}

typedef sz_status_t (*cpu_query_t)(sz_capability_t *);
typedef sz_status_t (*gpu_query_t)(sz_size_t, sz_capability_t *);

/** Returns the mask that the query of the device's kind writes as a BigInt, or throws. */
static napi_value query_capabilities(napi_env env, napi_callback_info info, cpu_query_t cpu, gpu_query_t cuda,
                                     gpu_query_t rocm, gpu_query_t metal) {
    uint32_t kind, ordinal;
    if (!read_device_arguments(env, info, 2, &kind, &ordinal)) return NULL;
    sz_capability_t capabilities = 0;
    sz_status_t status;
    switch (kind) {
    case device_cpu_k: status = cpu(&capabilities); break;
    case device_cuda_k: status = cuda(ordinal, &capabilities); break;
    case device_rocm_k: status = rocm(ordinal, &capabilities); break;
    case device_metal_k: status = metal(ordinal, &capabilities); break;
    default: status = sz_missing_gpu_k;
    }
    if (!check_status(env, status)) return NULL;
    napi_value result;
    napi_create_bigint_uint64(env, (uint64_t)capabilities, &result);
    return result;
}

/** Counts the devices of a kind: one CPU, or the GPUs its runtime sees, zero without one. */
napi_value deviceCountAPI(napi_env env, napi_callback_info info) {
    uint32_t kind;
    if (!read_device_arguments(env, info, 1, &kind, NULL)) return NULL;
    sz_size_t count = 1;
    sz_status_t status = sz_success_k;
    switch (kind) {
    case device_cpu_k: break;
    case device_cuda_k: status = sz_count_devices_cuda(&count); break;
    case device_rocm_k: status = sz_count_devices_rocm(&count); break;
    case device_metal_k: status = sz_count_devices_metal(&count); break;
    default: check_status(env, sz_missing_gpu_k); return NULL;
    }
    if (status == sz_missing_gpu_k) count = 0;
    else if (!check_status(env, status)) return NULL;
    napi_value result;
    napi_create_uint32(env, (uint32_t)count, &result);
    return result;
}

/** The capabilities a device of a kind and ordinal runs, whether or not they were compiled in. */
napi_value capabilitiesDetectedAPI(napi_env env, napi_callback_info info) {
    return query_capabilities(env, info, sz_capabilities_detected_cpu, sz_capabilities_detected_cuda,
                              sz_capabilities_detected_rocm, sz_capabilities_detected_metal);
}

/** The capabilities compiled in that a device of a kind and ordinal runs, offered or not. */
napi_value capabilitiesCompiledAPI(napi_env env, napi_callback_info info) {
    return query_capabilities(env, info, sz_capabilities_compiled_cpu, sz_capabilities_compiled_cuda,
                              sz_capabilities_compiled_rocm, sz_capabilities_compiled_metal);
}

/** The mask a device's calls pass; on the CPU, the one every call of this addon dispatches over. */
napi_value capabilitiesEnabledAPI(napi_env env, napi_callback_info info) {
    return query_capabilities(env, info, sz_capabilities_enabled_cpu, sz_capabilities_enabled_cuda,
                              sz_capabilities_enabled_rocm, sz_capabilities_enabled_metal);
}

/** Builds the @c Capability object, mapping each capability's name to its BigInt bit, and the
 *  @c cpus, @c gpus and @c any groups to theirs. */
static napi_status create_capability_names(napi_env env, napi_value *names) {
    napi_value value;
    napi_status status = napi_create_object(env, names);
    if (status != napi_ok) return status;
    for (unsigned shift = 0; shift != 64; ++shift) {
        sz_capability_t const bit = (sz_capability_t)1 << shift;
        char name[STRINGZILLA_CAPABILITIES_NAME_CAPACITY];
        if (!sz_capabilities_name(bit, name, sizeof(name))) continue;
        if ((status = napi_create_bigint_uint64(env, (uint64_t)bit, &value)) != napi_ok ||
            (status = napi_set_named_property(env, *names, name, value)) != napi_ok)
            return status;
    }
    struct {
        char const *name;
        sz_capability_t mask;
    } const groups[] = {{"cpus", sz_cap_cpus_k}, {"gpus", sz_cap_gpus_k}, {"any", sz_cap_any_k}};
    for (size_t group = 0; group != sizeof(groups) / sizeof(groups[0]); ++group)
        if ((status = napi_create_bigint_uint64(env, (uint64_t)groups[group].mask, &value)) != napi_ok ||
            (status = napi_set_named_property(env, *names, groups[group].name, value)) != napi_ok)
            return status;
    return napi_ok;
}

/** Which of the five families a prepared engine belongs to. */
typedef enum {
    levenshtein_family_k,
    ngrams_family_k,
    substrings_family_k,
    regex_family_k,
    subdocuments_family_k,
} engine_family_t;

/** A prepared batch or vocabulary, owned by the JavaScript object that holds it. */
typedef struct {
    engine_family_t family;
    union {
        sz_levenshtein_engine_t levenshtein;
        sz_ngrams_engine_t ngrams;
        sz_substrings_engine_t substrings;
        sz_regex_engine_t regex;
        sz_subdocuments_engine_t subdocuments;
    } as;
} engine_t;

static void engine_cleanup(napi_env env, void *data, void *hint) {
    engine_t *engine = data;
    switch (engine->family) {
    case levenshtein_family_k: sz_levenshtein_engine_free(&engine->as.levenshtein, NULL); break;
    case ngrams_family_k: sz_ngrams_engine_free(&engine->as.ngrams, NULL); break;
    case substrings_family_k: sz_substrings_engine_free(&engine->as.substrings, NULL); break;
    case regex_family_k: sz_regex_engine_free(&engine->as.regex, NULL); break;
    case subdocuments_family_k: sz_subdocuments_engine_free(&engine->as.subdocuments, NULL); break;
    }
    free(engine);
}

/** Reads a size @c engines.ts passes as a BigInt. */
static sz_size_t size_from_js(napi_env env, napi_value value) {
    uint64_t size = 0;
    bool lossless;
    napi_get_value_bigint_uint64(env, value, &size, &lossless);
    return (sz_size_t)size;
}

static sz_f32_t float_from_js(napi_env env, napi_value value) {
    double number = 0;
    napi_get_value_double(env, value, &number);
    return (sz_f32_t)number;
}

static int enum_from_js(napi_env env, napi_value value) {
    int32_t number = 0;
    napi_get_value_int32(env, value, &number);
    return number;
}

/** The memory of a typed array, and its @p length if asked, or NULL for @c undefined. */
static void *array_from_js(napi_env env, napi_value value, size_t *length) {
    void *data = NULL;
    napi_get_typedarray_info(env, value, NULL, length, &data, NULL, NULL);
    return data;
}

/** Reads the bytes and the offsets of a @c Strings, or throws. */
static bool strings_from_js(napi_env env, napi_value const *args, sz_strings_view_t *strings) {
    size_t length = 0, offsets_length = 0;
    napi_typedarray_type type = napi_uint8_array;
    void *const bytes = array_from_js(env, args[0], &length);
    void *offsets = NULL;
    napi_get_typedarray_info(env, args[1], &type, &offsets_length, &offsets, NULL, NULL);
    sz_bool_t const is_large = type == napi_biguint64_array || type == napi_bigint64_array ? sz_true_k : sz_false_k;
    bool const is_small = type == napi_uint32_array || type == napi_int32_array;
    if (offsets_length && (is_large || is_small) &&
        strings_from_tape(strings, bytes, length, offsets, offsets_length - 1, is_large) == sz_success_k)
        return true;
    napi_throw_range_error(env, NULL, "The offsets of the strings step back or leave their bytes");
    return false;
}

/** What a call to an engine reports: its status and the two words the verb writes. */
static napi_value verdict_to_js(napi_env env, sz_status_t status, sz_size_t malformed, sz_size_t overflow) {
    napi_value verdict, value;
    napi_create_object(env, &verdict);
    napi_create_int32(env, status, &value);
    napi_set_named_property(env, verdict, "status", value);
    napi_create_int64(env, (int64_t)malformed, &value);
    napi_set_named_property(env, verdict, "malformed", value);
    napi_create_int64(env, (int64_t)overflow, &value);
    napi_set_named_property(env, verdict, "overflow", value);
    return verdict;
}

/** Prepares an engine of the family of the first argument from the @c Strings of the next two, with
 *  the rest being the settings of that family. */
napi_value prepareEngineAPI(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    sz_strings_view_t strings;
    if (!strings_from_js(env, args + 1, &strings)) return NULL;
    engine_t *engine = calloc(1, sizeof(engine_t));
    if (!engine) {
        napi_throw_error(env, NULL, sz_status_name(sz_bad_alloc_k));
        return NULL;
    }
    engine->family = (engine_family_t)enum_from_js(env, args[0]);
    napi_value const *const settings = args + 3;
    sz_status_t status = sz_unsupported_k;
    sz_size_t malformed = 0, bytes = 0;
    sz_capability_t capability = 0;
    switch (engine->family) {
    case levenshtein_family_k: {
        sz_levenshtein_engine_t *const levenshtein = &engine->as.levenshtein;
        sz_levenshtein_symbol_t const symbol = (sz_levenshtein_symbol_t)enum_from_js(env, settings[0]);
        status = sz_levenshtein_engine_init(levenshtein, &strings, symbol, NULL, sz_cap_cpus_k, NULL);
        bytes = levenshtein->tables.bytes, capability = levenshtein->capability;
        break;
    }
    case ngrams_family_k: {
        sz_ngrams_engine_t *const ngrams = &engine->as.ngrams;
        size_t widths_count = 0;
        sz_size_t const *const widths = array_from_js(env, settings[0], &widths_count);
        status = sz_ngrams_engine_init(ngrams, &strings, widths, widths_count, 0, NULL, sz_cap_cpus_k, NULL);
        bytes = ngrams->tables.bytes, capability = ngrams->capability;
        break;
    }
    case substrings_family_k: {
        sz_substrings_engine_t *const substrings = &engine->as.substrings;
        sz_case_sensitivity_t const case_sensitivity = (sz_case_sensitivity_t)enum_from_js(env, settings[0]);
        sz_substrings_overlap_policy_t const policy = (sz_substrings_overlap_policy_t)enum_from_js(env, settings[1]);
        status = sz_substrings_engine_init(substrings, &strings, case_sensitivity, policy,
                                           size_from_js(env, settings[2]), 0, 0, NULL, sz_cap_cpus_k, NULL);
        bytes = substrings->tables.bytes, capability = substrings->capability;
        break;
    }
    case regex_family_k: {
        sz_regex_engine_t *const regex = &engine->as.regex;
        sz_case_sensitivity_t const case_sensitivity = (sz_case_sensitivity_t)enum_from_js(env, settings[0]);
        status = sz_regex_engine_init(regex, &strings, case_sensitivity, 0, &malformed, NULL, sz_cap_cpus_k, NULL);
        bytes = regex->tables.bytes, capability = regex->capability;
        break;
    }
    case subdocuments_family_k: {
        sz_subdocuments_engine_t *const subdocuments = &engine->as.subdocuments;
        sz_subdocuments_format_t const format = (sz_subdocuments_format_t)enum_from_js(env, settings[0]);
        status = sz_subdocuments_engine_init(subdocuments, &strings, format, sz_subdocuments_options_none_k, &malformed,
                                             NULL, sz_cap_cpus_k, NULL);
        bytes = subdocuments->tables.bytes + subdocuments->regex.tables.bytes;
        capability = subdocuments->capability;
        break;
    }
    }

    napi_value const prepared = verdict_to_js(env, status, malformed, 0);
    if (status != sz_success_k) {
        free(engine);
        return prepared;
    }
    napi_value handle, value;
    if (napi_create_external(env, engine, engine_cleanup, NULL, &handle) != napi_ok) {
        engine_cleanup(env, engine, NULL);
        return NULL;
    }
    napi_set_named_property(env, prepared, "handle", handle);
    napi_create_int64(env, (int64_t)bytes, &value);
    napi_set_named_property(env, prepared, "byteLength", value);
    napi_create_bigint_uint64(env, (uint64_t)capability, &value);
    napi_set_named_property(env, prepared, "capabilities", value);
    return prepared;
}

/** One call to an engine: what every verb reads, the scratch it runs in and the words it writes. */
typedef struct {
    napi_env env;
    engine_t *engine;
    sz_strings_view_t texts;
    sz_stream_or_threads_t stream;

    /** The arguments of the verb alone, in the order C takes them. */
    napi_value args[8];

    sz_allocator_t allocator;
    void *workspace;
    sz_size_t workspace_bytes;
    sz_size_t malformed, overflow;
} verb_t;

/** Reads the engine, the threads and the @c Strings leading the arguments of a verb, or throws. */
static bool verb_from_js(napi_env env, napi_callback_info info, verb_t *verb) {
    size_t argc = 12;
    napi_value args[12];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);
    memset(verb, 0, sizeof(*verb));
    verb->env = env;
    memcpy(verb->args, args + 4, sizeof(verb->args));
    verb->stream.threads = size_from_js(env, args[1]);
    void *engine = NULL;
    if (napi_get_value_external(env, args[0], &engine) != napi_ok) {
        napi_throw_type_error(env, NULL, "Expected a prepared engine");
        return false;
    }
    verb->engine = engine;
    return strings_from_js(env, args + 2, &verb->texts);
}

/** Bytes the texts of @p verb span together. */
static sz_size_t verb_texts_bytes(verb_t const *verb) {
    sz_strings_view_t const *const texts = &verb->texts;
    if (texts->layout == sz_strings_u32_tape_k)
        return texts->data.u32_tape.offsets[texts->count] - texts->data.u32_tape.offsets[0];
    return (sz_size_t)(texts->data.u64_tape.offsets[texts->count] - texts->data.u64_tape.offsets[0]);
}

/** Allocates the workspace a query with @p status asked for. */
static sz_status_t verb_allocate(verb_t *verb, sz_status_t status, sz_workspace_t const *needed) {
    sz_size_t const bytes = needed->device.fastest_bytes;
    if (status != sz_success_k || !bytes) return status;
    status = sz_allocator_init_device_best(&verb->allocator, sz_cap_cpus_k);
    if (status != sz_success_k) return status;
    verb->workspace = verb->allocator.allocate(bytes, verb->allocator.handle, NULL);
    if (!verb->workspace) return sz_bad_alloc_k;
    verb->workspace_bytes = bytes;
    return sz_success_k;
}

/** Sizes and allocates the workspace of any verb but the sketches', which take slots as well. */
static sz_status_t verb_begin(verb_t *verb) {
    sz_size_t const count = verb->texts.count, longest = strings_longest(&verb->texts);
    sz_stream_or_threads_t const stream = verb->stream;
    sz_workspace_t needed = {0};
    sz_status_t status = sz_unsupported_k;
    switch (verb->engine->family) {
    case levenshtein_family_k:
        status = sz_parallel_levenshtein_distances_workspace(&verb->engine->as.levenshtein, count,
                                                             verb_texts_bytes(verb), &needed, stream);
        break;
    case ngrams_family_k:
        status = sz_parallel_ngrams_overlaps_workspace(&verb->engine->as.ngrams, count, longest, &needed, stream);
        break;
    case substrings_family_k:
        status = sz_parallel_substrings_workspace(&verb->engine->as.substrings, count, longest, &needed, stream);
        break;
    case regex_family_k:
        status = sz_parallel_regex_workspace(&verb->engine->as.regex, count, longest, &needed, stream);
        break;
    case subdocuments_family_k:
        status = sz_parallel_subdocuments_workspace(&verb->engine->as.subdocuments, count, longest, &needed, stream);
        break;
    }
    return verb_allocate(verb, status, &needed);
}

/** Frees the workspace and returns the verdict of the call. */
static napi_value verb_end(verb_t *verb, sz_status_t status) {
    if (verb->workspace) verb->allocator.free(verb->workspace, verb->workspace_bytes, verb->allocator.handle, NULL);
    return verdict_to_js(verb->env, status, verb->malformed, verb->overflow);
}

napi_value levenshteinDistancesAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_levenshtein_distances(
            &verb.engine->as.levenshtein, &verb.texts, array_from_js(env, verb.args[0], NULL),
            array_from_js(env, verb.args[1], NULL), size_from_js(env, verb.args[2]),
            array_from_js(env, verb.args[3], NULL), size_from_js(env, verb.args[4]), verb.workspace,
            verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value ngramsOverlapsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_ngrams_overlaps(&verb.engine->as.ngrams, &verb.texts, float_from_js(env, verb.args[0]),
                                             array_from_js(env, verb.args[1], NULL), size_from_js(env, verb.args[2]),
                                             size_from_js(env, verb.args[3]), verb.workspace, verb.workspace_bytes,
                                             verb.stream);
    return verb_end(&verb, status);
}

napi_value ngramsSketchesAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_ngrams_engine_t const *const engine = &verb.engine->as.ngrams;
    sz_size_t const slots = size_from_js(env, verb.args[0]);
    sz_workspace_t needed = {0};
    sz_status_t status = sz_parallel_ngrams_sketches_workspace(engine, verb.texts.count, strings_longest(&verb.texts),
                                                               slots, &needed, verb.stream);
    status = verb_allocate(&verb, status, &needed);
    if (status == sz_success_k)
        status = sz_parallel_ngrams_sketches(engine, &verb.texts, slots, array_from_js(env, verb.args[1], NULL),
                                             size_from_js(env, verb.args[2]), verb.workspace, verb.workspace_bytes,
                                             verb.stream);
    return verb_end(&verb, status);
}

napi_value substringsContainsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_substrings_contains(&verb.engine->as.substrings, &verb.texts,
                                                 array_from_js(env, verb.args[0], NULL), verb.workspace,
                                                 verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value substringsCountsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_substrings_counts(&verb.engine->as.substrings, &verb.texts,
                                               array_from_js(env, verb.args[0], NULL), size_from_js(env, verb.args[1]),
                                               &verb.overflow, verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value substringsFindAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_substrings_find(&verb.engine->as.substrings, &verb.texts,
                                             array_from_js(env, verb.args[0], NULL), size_from_js(env, verb.args[1]),
                                             array_from_js(env, verb.args[2], NULL), &verb.overflow, verb.workspace,
                                             verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value substringsReplaceAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    sz_strings_view_t replacements;
    if (!verb_from_js(env, info, &verb) || !strings_from_js(env, verb.args, &replacements)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_substrings_replace(&verb.engine->as.substrings, &verb.texts, &replacements,
                                                array_from_js(env, verb.args[2], NULL), size_from_js(env, verb.args[3]),
                                                array_from_js(env, verb.args[4], NULL), &verb.overflow, verb.workspace,
                                                verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value substringsBm25ScoresAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_substrings_bm25_t parameters;
    parameters.term_frequency_saturation = float_from_js(env, verb.args[1]);
    parameters.length_normalization = float_from_js(env, verb.args[2]);
    parameters.average_document_length = float_from_js(env, verb.args[3]);
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_substrings_bm25_scores(
            &verb.engine->as.substrings, &verb.texts, array_from_js(env, verb.args[0], NULL), &parameters,
            array_from_js(env, verb.args[4], NULL), array_from_js(env, verb.args[5], NULL),
            size_from_js(env, verb.args[6]), verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value regexContainsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_regex_contains(&verb.engine->as.regex, &verb.texts, array_from_js(env, verb.args[0], NULL),
                                            &verb.overflow, verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value regexCountsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_regex_counts(&verb.engine->as.regex, &verb.texts, array_from_js(env, verb.args[0], NULL),
                                          size_from_js(env, verb.args[1]), &verb.overflow, verb.workspace,
                                          verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value regexFindAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_regex_find(&verb.engine->as.regex, &verb.texts, array_from_js(env, verb.args[0], NULL),
                                        size_from_js(env, verb.args[1]), array_from_js(env, verb.args[2], NULL),
                                        &verb.overflow, verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value regexReplaceAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    sz_strings_view_t replacements;
    if (!verb_from_js(env, info, &verb) || !strings_from_js(env, verb.args, &replacements)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_regex_replace(&verb.engine->as.regex, &verb.texts, &replacements,
                                           array_from_js(env, verb.args[2], NULL), size_from_js(env, verb.args[3]),
                                           array_from_js(env, verb.args[4], NULL), &verb.overflow, verb.workspace,
                                           verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value regexExtractAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_regex_extract(&verb.engine->as.regex, &verb.texts, size_from_js(env, verb.args[0]),
                                           array_from_js(env, verb.args[1], NULL), size_from_js(env, verb.args[2]),
                                           array_from_js(env, verb.args[3], NULL), &verb.overflow, verb.workspace,
                                           verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value subdocumentsContainsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_subdocuments_contains(&verb.engine->as.subdocuments, &verb.texts,
                                                   array_from_js(env, verb.args[0], NULL), &verb.malformed,
                                                   &verb.overflow, verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value subdocumentsCountsAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_subdocuments_counts(&verb.engine->as.subdocuments, &verb.texts,
                                                 array_from_js(env, verb.args[0], NULL),
                                                 size_from_js(env, verb.args[1]), &verb.malformed, &verb.overflow,
                                                 verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

napi_value subdocumentsFindAPI(napi_env env, napi_callback_info info) {
    verb_t verb;
    if (!verb_from_js(env, info, &verb)) return NULL;
    sz_status_t status = verb_begin(&verb);
    if (status == sz_success_k)
        status = sz_parallel_subdocuments_find(&verb.engine->as.subdocuments, &verb.texts,
                                               array_from_js(env, verb.args[0], NULL), size_from_js(env, verb.args[1]),
                                               array_from_js(env, verb.args[2], NULL), &verb.malformed, &verb.overflow,
                                               verb.workspace, verb.workspace_bytes, verb.stream);
    return verb_end(&verb, status);
}

/** Processors this process may run on, what @c Stream.cpu(0) stands for. */
napi_value concurrencyAPI(napi_env env, napi_callback_info info) {
    napi_value result;
    napi_create_int64(env, (int64_t)sz_parallel_concurrency(), &result);
    return result;
}

/** Throws unless the status an engine reported is a success. */
napi_value checkStatusAPI(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value arg;
    napi_get_cb_info(env, info, &argc, &arg, NULL, NULL);
    check_status(env, (sz_status_t)enum_from_js(env, arg));
    return NULL;
}

napi_value Init(napi_env env, napi_value exports) {
    // Create Hasher class constructor
    napi_value hasherClass;
    napi_property_descriptor hasherProps[] = {
        {"update", 0, hasherUpdate, 0, 0, 0, napi_default, 0},
        {"digest", 0, hasherDigest, 0, 0, 0, napi_default, 0},
        {"reset", 0, hasherReset, 0, 0, 0, napi_default, 0},
    };
    napi_define_class(env, "Hasher", NAPI_AUTO_LENGTH, hasherConstructor, NULL,
                      sizeof(hasherProps) / sizeof(hasherProps[0]), hasherProps, &hasherClass);

    // Create Sha256 class constructor
    napi_value sha256HasherClass;
    napi_property_descriptor sha256HasherProps[] = {
        {"update", 0, sha256HasherUpdate, 0, 0, 0, napi_default, 0},
        {"digest", 0, sha256HasherDigest, 0, 0, 0, napi_default, 0},
        {"hexdigest", 0, sha256HasherHexdigest, 0, 0, 0, napi_default, 0},
        {"reset", 0, sha256HasherReset, 0, 0, 0, napi_default, 0},
    };
    napi_define_class(env, "Sha256", NAPI_AUTO_LENGTH, sha256HasherConstructor, NULL,
                      sizeof(sha256HasherProps) / sizeof(sha256HasherProps[0]), sha256HasherProps, &sha256HasherClass);

    // Create Utf8UncasedNeedle class constructor
    napi_value utf8NeedleClass;
    napi_property_descriptor utf8NeedleProps[] = {
        {"findIn", 0, utf8UncasedNeedleFindIn, 0, 0, 0, napi_default, 0},
    };
    napi_define_class(env, "Utf8UncasedNeedle", NAPI_AUTO_LENGTH, utf8UncasedNeedleConstructor, NULL,
                      sizeof(utf8NeedleProps) / sizeof(utf8NeedleProps[0]), utf8NeedleProps, &utf8NeedleClass);

    // Create the four TR29/UAX14 segmenter classes sharing one implementation, parameterized by kernel
    napi_value global, symbol, symbolIterator;
    napi_get_global(env, &global);
    napi_get_named_property(env, global, "Symbol", &symbol);
    napi_get_named_property(env, symbol, "iterator", &symbolIterator);
    napi_property_descriptor segmenterProps[] = {
        {"next", 0, utf8SegmentsNext, 0, 0, 0, napi_default, 0},
        {0, symbolIterator, returnThis, 0, 0, 0, napi_default, 0},
    };
    napi_value utf8WordbreaksClass, utf8GraphemesClass, utf8SentencesClass, utf8LinebreaksClass;
    napi_define_class(env, "Utf8Wordbreaks", NAPI_AUTO_LENGTH, utf8SegmentsConstructor,
                      (void *)&sz_utf8_wordbreaks_best, sizeof(segmenterProps) / sizeof(segmenterProps[0]),
                      segmenterProps, &utf8WordbreaksClass);
    napi_define_class(env, "Utf8Graphemes", NAPI_AUTO_LENGTH, utf8SegmentsConstructor, (void *)&sz_utf8_graphemes_best,
                      sizeof(segmenterProps) / sizeof(segmenterProps[0]), segmenterProps, &utf8GraphemesClass);
    napi_define_class(env, "Utf8Sentences", NAPI_AUTO_LENGTH, utf8SegmentsConstructor, (void *)&sz_utf8_sentences_best,
                      sizeof(segmenterProps) / sizeof(segmenterProps[0]), segmenterProps, &utf8SentencesClass);
    napi_define_class(env, "Utf8Linebreaks", NAPI_AUTO_LENGTH, utf8SegmentsConstructor,
                      (void *)&sz_utf8_linebreaks_best, sizeof(segmenterProps) / sizeof(segmenterProps[0]),
                      segmenterProps, &utf8LinebreaksClass);

    // Define function exports
    napi_property_descriptor findDesc = {"find", 0, findAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor findLastDesc = {"findLast", 0, findLastAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor findByteDesc = {"findByte", 0, findByteAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor findLastByteDesc = {"findLastByte", 0, findLastByteAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor findByteFromDesc = {"findByteFrom", 0, findByteFromAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor findLastByteFromDesc = {"findLastByteFrom", 0, findLastByteFromAPI, 0, 0, 0,
                                                     napi_default,       0};
    napi_property_descriptor countDesc = {"count", 0, countAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor hashDesc = {"hash", 0, hashAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor sha256Desc = {"sha256", 0, sha256API, 0, 0, 0, napi_default, 0};
    napi_property_descriptor equalDesc = {"equal", 0, equalAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor compareDesc = {"compare", 0, compareAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor byteSumDesc = {"byteSum", 0, byteSumAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor utf8UncasedFoldDesc = {"utf8UncasedFold", 0, utf8UncasedFoldAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor utf8UncasedSearchDesc = {"utf8UncasedSearch", 0, utf8UncasedSearchAPI, 0, 0, 0,
                                                      napi_default,        0};
    napi_property_descriptor utf8NormalizeDesc = {"utf8Normalize", 0, utf8NormalizeAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor utf8CountDesc = {"utf8Count", 0, utf8CountAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor utf8SeekDesc = {"utf8Seek", 0, utf8SeekAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor utf8FindDenormalizedDesc = {"utf8FindDenormalized", 0, utf8FindDenormalizedAPI, 0, 0, 0,
                                                         napi_default,           0};
    napi_property_descriptor utf8WordsDesc = {"Utf8Wordbreaks", 0, 0, 0, 0, utf8WordbreaksClass, napi_default, 0};
    napi_property_descriptor utf8GraphemesDesc = {"Utf8Graphemes", 0, 0, 0, 0, utf8GraphemesClass, napi_default, 0};
    napi_property_descriptor utf8SentencesDesc = {"Utf8Sentences", 0, 0, 0, 0, utf8SentencesClass, napi_default, 0};
    napi_property_descriptor utf8LinebreaksDesc = {"Utf8Linebreaks", 0, 0, 0, 0, utf8LinebreaksClass, napi_default, 0};
    napi_property_descriptor hasherDesc = {"Hasher", 0, 0, 0, 0, hasherClass, napi_default, 0};
    napi_property_descriptor sha256HasherDesc = {"Sha256", 0, 0, 0, 0, sha256HasherClass, napi_default, 0};
    napi_property_descriptor utf8NeedleDesc = {"Utf8UncasedNeedle", 0, 0, 0, 0, utf8NeedleClass, napi_default, 0};

    napi_property_descriptor deviceCountDesc = {"deviceCount", 0, deviceCountAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor capabilitiesDetectedDesc = {"capabilitiesDetected", 0, capabilitiesDetectedAPI, 0, 0, 0,
                                                         napi_default,           0};
    napi_property_descriptor capabilitiesCompiledDesc = {"capabilitiesCompiled", 0, capabilitiesCompiledAPI, 0, 0, 0,
                                                         napi_default,           0};
    napi_property_descriptor capabilitiesEnabledDesc = {"capabilitiesEnabled", 0, capabilitiesEnabledAPI, 0, 0, 0,
                                                        napi_default,          0};
    napi_value capability_names;
    if (create_capability_names(env, &capability_names) != napi_ok) return NULL;
    napi_property_descriptor capabilityDesc = {"Capability", 0, 0, 0, 0, capability_names, napi_default, 0};

    napi_property_descriptor properties[] = {
        findDesc,
        findLastDesc,
        findByteDesc,
        findLastByteDesc,
        findByteFromDesc,
        findLastByteFromDesc,
        countDesc,
        hashDesc,
        sha256Desc,
        equalDesc,
        compareDesc,
        byteSumDesc,
        utf8UncasedFoldDesc,
        utf8UncasedSearchDesc,
        utf8NormalizeDesc,
        utf8CountDesc,
        utf8SeekDesc,
        utf8FindDenormalizedDesc,
        utf8WordsDesc,
        utf8GraphemesDesc,
        utf8SentencesDesc,
        utf8LinebreaksDesc,
        hasherDesc,
        sha256HasherDesc,
        utf8NeedleDesc,
        deviceCountDesc,
        capabilitiesDetectedDesc,
        capabilitiesCompiledDesc,
        capabilitiesEnabledDesc,
        capabilityDesc,
        {"prepareEngine", 0, prepareEngineAPI, 0, 0, 0, napi_default, 0},
        {"levenshteinDistances", 0, levenshteinDistancesAPI, 0, 0, 0, napi_default, 0},
        {"ngramsOverlaps", 0, ngramsOverlapsAPI, 0, 0, 0, napi_default, 0},
        {"ngramsSketches", 0, ngramsSketchesAPI, 0, 0, 0, napi_default, 0},
        {"substringsContains", 0, substringsContainsAPI, 0, 0, 0, napi_default, 0},
        {"substringsCounts", 0, substringsCountsAPI, 0, 0, 0, napi_default, 0},
        {"substringsFind", 0, substringsFindAPI, 0, 0, 0, napi_default, 0},
        {"substringsReplace", 0, substringsReplaceAPI, 0, 0, 0, napi_default, 0},
        {"substringsBm25Scores", 0, substringsBm25ScoresAPI, 0, 0, 0, napi_default, 0},
        {"regexContains", 0, regexContainsAPI, 0, 0, 0, napi_default, 0},
        {"regexCounts", 0, regexCountsAPI, 0, 0, 0, napi_default, 0},
        {"regexFind", 0, regexFindAPI, 0, 0, 0, napi_default, 0},
        {"regexReplace", 0, regexReplaceAPI, 0, 0, 0, napi_default, 0},
        {"regexExtract", 0, regexExtractAPI, 0, 0, 0, napi_default, 0},
        {"subdocumentsContains", 0, subdocumentsContainsAPI, 0, 0, 0, napi_default, 0},
        {"subdocumentsCounts", 0, subdocumentsCountsAPI, 0, 0, 0, napi_default, 0},
        {"subdocumentsFind", 0, subdocumentsFindAPI, 0, 0, 0, napi_default, 0},
        {"concurrency", 0, concurrencyAPI, 0, 0, 0, napi_default, 0},
        {"checkStatus", 0, checkStatusAPI, 0, 0, 0, napi_default, 0},
    };

    // Define the properties on the `exports` object
    size_t propertyCount = sizeof(properties) / sizeof(properties[0]);
    napi_define_properties(env, exports, propertyCount, properties);

    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
