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

#include <stringzilla/stringzilla.h> // `sz_*` functions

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

static napi_value makeFindResultObject(napi_env env, int64_t index, uint64_t length) {
    napi_value js_obj;
    napi_create_object(env, &js_obj);

    napi_value js_index;
    if (index < 0) napi_create_bigint_int64(env, -1, &js_index);
    else napi_create_bigint_uint64(env, (uint64_t)index, &js_index);

    napi_value js_length;
    napi_create_bigint_uint64(env, (uint64_t)length, &js_length);

    napi_set_named_property(env, js_obj, "index", js_index);
    napi_set_named_property(env, js_obj, "length", js_length);

    return js_obj;
}

/** Reads both arguments as Buffers, or throws. */
static bool read_two_buffers(napi_env env, napi_callback_info info, sz_string_view_t *first, sz_string_view_t *second) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);
    if (napi_get_buffer_info(env, args[0], (void **)&first->start, &first->length) != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return false;
    }
    if (napi_get_buffer_info(env, args[1], (void **)&second->start, &second->length) != napi_ok) {
        napi_throw_error(env, NULL, "Second argument must be a Buffer");
        return false;
    }
    return true;
}

/** The offset of @p found from @p start as a BigInt, or -1 when nothing was found. */
static napi_value offset_or_minus_one(napi_env env, sz_cptr_t start, sz_cptr_t found) {
    napi_value result;
    napi_create_bigint_int64(env, found ? (int64_t)(found - start) : -1, &result);
    return result;
}

napi_value indexOfAPI(napi_env env, napi_callback_info info) {
    sz_string_view_t haystack, needle;
    if (!read_two_buffers(env, info, &haystack, &needle)) return NULL;
    // An empty needle matches at the start, even of an empty haystack without a pointer
    if (!needle.length) {
        napi_value js_result;
        napi_create_bigint_int64(env, 0, &js_result);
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

    if (argc < 1) {
        napi_throw_error(env, NULL, "utf8UncasedFold(buffer, validate?) expects at least 1 argument");
        return NULL;
    }

    void *source_data;
    size_t source_length;
    napi_status status = napi_get_buffer_info(env, args[0], &source_data, &source_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed((sz_cptr_t)source_data, source_length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    // Worst-case expansion is 3x. See `sz_utf8_uncased_fold_best` docs.
    size_t capacity = source_length * 3;
    void *destination = capacity ? malloc(capacity) : NULL;
    if (capacity && !destination) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }

    sz_size_t out_length = 0;
    if (source_length &&
        !check_status(env, sz_utf8_uncased_fold_best((sz_cptr_t)source_data, source_length, (sz_ptr_t)destination,
                                                     &out_length, sz_cap_cpus_k, NULL))) {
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

napi_value utf8UncasedFindAPI(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    if (argc < 2) {
        napi_throw_error(env, NULL, "utf8UncasedFind(haystack, needle, validate?) expects at least 2 arguments");
        return NULL;
    }

    void *haystack_data, *needle_data;
    size_t haystack_length, needle_length;
    napi_status status = napi_get_buffer_info(env, args[0], &haystack_data, &haystack_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }
    status = napi_get_buffer_info(env, args[1], &needle_data, &needle_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Second argument must be a Buffer");
        return NULL;
    }

    bool validate = false;
    if (argc > 2) { napi_get_value_bool(env, args[2], &validate); }
    if (validate && (sz_utf8_find_malformed((sz_cptr_t)haystack_data, haystack_length) != STRINGZILLA_NULL_CHAR ||
                     sz_utf8_find_malformed((sz_cptr_t)needle_data, needle_length) != STRINGZILLA_NULL_CHAR)) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    sz_utf8_uncased_needle_t prepared;
    sz_cptr_t match;
    sz_size_t match_length = 0;
    if (!check_status(env, sz_utf8_uncased_needle_init_best((sz_cptr_t)needle_data, needle_length, &prepared,
                                                            sz_cap_cpus_k, NULL)) ||
        !check_status(env, sz_utf8_uncased_search_best((sz_cptr_t)haystack_data, haystack_length, &prepared, &match,
                                                       &match_length, sz_cap_cpus_k, NULL)))
        return NULL;

    if (!match) return makeFindResultObject(env, -1, 0);
    return makeFindResultObject(env, (int64_t)(match - (sz_cptr_t)haystack_data), (uint64_t)match_length);
}

/** Prepares a @c Utf8UncasedNeedle over its own copy of the needle bytes, stored right after the
 *  prepared struct, so later writes to the source Buffer cannot reach it. */
napi_value utf8UncasedNeedleConstructor(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    if (argc < 1) {
        napi_throw_error(env, NULL, "Utf8UncasedNeedle(needle, validate?) expects at least 1 argument");
        return NULL;
    }

    void *needle_data;
    size_t needle_length;
    napi_status status = napi_get_buffer_info(env, args[0], &needle_data, &needle_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed((sz_cptr_t)needle_data, needle_length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Needle is not valid UTF-8");
        return NULL;
    }

    sz_utf8_uncased_needle_t *needle = (sz_utf8_uncased_needle_t *)malloc(sizeof(*needle) + needle_length);
    if (!needle) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }
    sz_ptr_t const needle_copy = (sz_ptr_t)(needle + 1);
    if (needle_length) memcpy(needle_copy, needle_data, needle_length);
    if (!check_status(env, sz_utf8_uncased_needle_init_best(needle_copy, needle_length, needle, sz_cap_cpus_k, NULL))) {
        free(needle);
        return NULL;
    }

    napi_wrap(env, js_this, needle, free_cleanup, NULL, NULL);
    return js_this;
}

napi_value utf8UncasedNeedleFindIn(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_value js_this;
    napi_get_cb_info(env, info, &argc, args, &js_this, NULL);

    if (argc < 1) {
        napi_throw_error(env, NULL, "findIn(haystack, validate?) expects at least 1 argument");
        return NULL;
    }

    sz_utf8_uncased_needle_t const *needle = unwrap_this(env, js_this);
    if (!needle) return NULL;

    void *haystack_data;
    size_t haystack_length;
    napi_status status = napi_get_buffer_info(env, args[0], &haystack_data, &haystack_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed((sz_cptr_t)haystack_data, haystack_length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Haystack is not valid UTF-8");
        return NULL;
    }

    sz_cptr_t match;
    sz_size_t match_length = 0;
    if (!check_status(env, sz_utf8_uncased_search_best((sz_cptr_t)haystack_data, haystack_length, needle, &match,
                                                       &match_length, sz_cap_cpus_k, NULL)))
        return NULL;
    if (!match) return makeFindResultObject(env, -1, 0);
    return makeFindResultObject(env, (int64_t)(match - (sz_cptr_t)haystack_data), (uint64_t)match_length);
}

napi_value utf8NormalizeAPI(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    if (argc < 2) {
        napi_throw_error(env, NULL, "utf8Normalize(buffer, form, validate?) expects at least 2 arguments");
        return NULL;
    }

    void *source_data;
    size_t source_length;
    napi_status status = napi_get_buffer_info(env, args[0], &source_data, &source_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    double form_double;
    status = napi_get_value_double(env, args[1], &form_double);
    if (status != napi_ok || form_double < 0 || form_double > 3) {
        napi_throw_error(env, NULL, "Second argument must be a Utf8NormalForm value (NFD, NFC, NFKD, or NFKC)");
        return NULL;
    }
    sz_normal_form_t form = (sz_normal_form_t)form_double;

    bool validate = false;
    if (argc > 2) { napi_get_value_bool(env, args[2], &validate); }
    if (validate && sz_utf8_find_malformed((sz_cptr_t)source_data, source_length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    size_t const capacity = sz_utf8_normalize_target_capacity(source_length, form);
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
    if (source_length &&
        !check_status(env, sz_utf8_normalize_best((sz_cptr_t)source_data, source_length, form, (sz_ptr_t)destination,
                                                  &out_length, sz_cap_cpus_k, NULL))) {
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

    if (argc < 2) {
        napi_throw_error(env, NULL, "utf8FindDenormalized(buffer, form) expects 2 arguments");
        return NULL;
    }

    void *source_data;
    size_t source_length;
    napi_status status = napi_get_buffer_info(env, args[0], &source_data, &source_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    double form_double;
    status = napi_get_value_double(env, args[1], &form_double);
    if (status != napi_ok || form_double < 0 || form_double > 3) {
        napi_throw_error(env, NULL, "Second argument must be a Utf8NormalForm value (NFD, NFC, NFKD, or NFKC)");
        return NULL;
    }
    sz_normal_form_t form = (sz_normal_form_t)form_double;

    sz_cptr_t violation;
    if (!check_status(env, sz_utf8_find_denormalized_best((sz_cptr_t)source_data, source_length, form, &violation,
                                                          sz_cap_cpus_k, NULL)))
        return NULL;

    napi_value js_result;
    if (violation == STRINGZILLA_NULL_CHAR) { napi_create_bigint_int64(env, -1, &js_result); }
    else { napi_create_bigint_uint64(env, violation - (sz_cptr_t)source_data, &js_result); }
    return js_result;
}

/** The dispatch point a segmenter class carries, like @c sz_utf8_wordbreaks_best. */
typedef sz_status_t (*utf8_segmenter_best_t)(sz_cptr_t, sz_size_t, sz_size_t *, sz_size_t, sz_size_t *, sz_capability_t,
                                             sz_stream_t);

/** A segmenter over a Buffer it keeps alive, yielding @c subarray views of it; the segments tile
 *  the text, so the next one always starts at @c cursor. */
typedef struct {
    napi_ref text_ref;
    sz_cptr_t text_data;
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

    if (argc < 1) {
        napi_throw_error(env, NULL, "Segmenter(buffer, validate?) expects at least 1 argument");
        return NULL;
    }

    void *text_data;
    size_t text_length;
    napi_status status = napi_get_buffer_info(env, args[0], &text_data, &text_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    bool validate = false;
    if (argc > 1) { napi_get_value_bool(env, args[1], &validate); }
    if (validate && sz_utf8_find_malformed((sz_cptr_t)text_data, text_length) != STRINGZILLA_NULL_CHAR) {
        napi_throw_error(env, NULL, "Input is not valid UTF-8");
        return NULL;
    }

    utf8_segments_t *segments = (utf8_segments_t *)malloc(sizeof(*segments));
    if (!segments) {
        napi_throw_error(env, NULL, "Memory allocation failed");
        return NULL;
    }
    segments->text_data = (sz_cptr_t)text_data;
    segments->text_length = (sz_size_t)text_length;
    segments->cursor = 0;
    segments->kernel = (utf8_segmenter_best_t)kernel;
    segments->batch_count = 0;
    segments->batch_index = 0;
    napi_create_reference(env, args[0], 1, &segments->text_ref);

    napi_wrap(env, js_this, segments, utf8_segments_cleanup, NULL, NULL);
    return js_this;
}

/** Returns the next segment as an iterator result, `{done, value}`, with a @c subarray view. */
napi_value utf8SegmentsNext(napi_env env, napi_callback_info info) {
    napi_value js_this;
    napi_get_cb_info(env, info, NULL, NULL, &js_this, NULL);

    utf8_segments_t *segments = unwrap_this(env, js_this);
    if (!segments) return NULL;

    napi_value js_result, js_done;
    napi_create_object(env, &js_result);
    if (segments->batch_index == segments->batch_count) {
        if (segments->cursor == segments->text_length) {
            napi_get_boolean(env, true, &js_done);
            napi_set_named_property(env, js_result, "done", js_done);
            return js_result;
        }
        sz_size_t count = 0;
        if (!check_status(env, segments->kernel(segments->text_data + segments->cursor,
                                                segments->text_length - segments->cursor, segments->batch_lengths,
                                                sz_iterators_default_steps_k, &count, sz_cap_cpus_k, NULL)))
            return NULL;
        segments->batch_count = count;
        segments->batch_index = 0;
    }

    napi_value js_text, js_subarray, js_bounds[2], js_value;
    napi_create_double(env, (double)segments->cursor, &js_bounds[0]);
    segments->cursor += segments->batch_lengths[segments->batch_index++];
    napi_create_double(env, (double)segments->cursor, &js_bounds[1]);
    napi_get_reference_value(env, segments->text_ref, &js_text);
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

    void *haystack_data, *needle_data;
    size_t haystack_length, needle_length;
    napi_status status = napi_get_buffer_info(env, args[0], &haystack_data, &haystack_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }
    status = napi_get_buffer_info(env, args[1], &needle_data, &needle_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Second argument must be a Buffer");
        return NULL;
    }

    bool overlap = false;
    if (argc > 2) { napi_get_value_bool(env, args[2], &overlap); }

    sz_string_view_t haystack = {(sz_cptr_t)haystack_data, haystack_length};
    sz_string_view_t needle = {(sz_cptr_t)needle_data, needle_length};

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
    napi_create_bigint_uint64(env, count, &js_count);
    return js_count;
}

napi_value hashAPI(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    // Get buffer info for data (zero-copy)
    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    // Get optional seed parameter (default to 0)
    sz_u64_t seed = 0;
    if (argc > 1 && !seed_from_js(env, args[1], &seed)) return NULL;

    // Compute hash using StringZilla
    sz_u64_t hash_result;
    if (!check_status(env,
                      sz_hash_best((sz_cptr_t)buffer_data, buffer_length, seed, &hash_result, sz_cap_cpus_k, NULL)))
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

    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a Buffer");
        return NULL;
    }

    if (!check_status(
            env, sz_hash_state_update_best(&hasher->state, (sz_cptr_t)buffer_data, buffer_length, sz_cap_cpus_k, NULL)))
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

    // Get buffer info for data (zero-copy)
    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a Buffer");
        return NULL;
    }

    // Compute SHA-256 using StringZilla
    sz_u8_t digest[32];
    sz_sha256_state_t state;
    if (!check_status(env, sz_sha256_state_init_best(&state, sz_cap_cpus_k, NULL)) ||
        !check_status(
            env, sz_sha256_state_update_best(&state, (sz_cptr_t)buffer_data, buffer_length, sz_cap_cpus_k, NULL)) ||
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

    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a Buffer");
        return NULL;
    }

    if (!check_status(env,
                      sz_sha256_state_update_best(state, (sz_cptr_t)buffer_data, buffer_length, sz_cap_cpus_k, NULL)))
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
        napi_create_bigint_int64(env, (int64_t)haystack.length, &js_result);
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

/** Finds the byte of the second argument in the Buffer of the first with @p find. */
static napi_value find_byte(napi_env env, napi_callback_info info, find_byte_kernel_t find) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);
    sz_string_view_t haystack;
    double value;
    if (napi_get_buffer_info(env, args[0], (void **)&haystack.start, &haystack.length) != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }
    if (napi_get_value_double(env, args[1], &value) != napi_ok) {
        napi_throw_error(env, NULL, "Second argument must be a number");
        return NULL;
    }
    char const byte = (char)(sz_u8_t)value;
    sz_cptr_t found;
    if (!check_status(env, find(haystack.start, haystack.length, &byte, &found, sz_cap_cpus_k, NULL))) return NULL;
    return offset_or_minus_one(env, haystack.start, found);
}

/** Finds any byte of the second Buffer in the first with @p find. */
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

    // Get buffer info for data (zero-copy)
    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a Buffer");
        return NULL;
    }

    // Compute byte sum using sz_bytesum_best
    sz_u64_t sum;
    if (!check_status(env, sz_bytesum_best((sz_cptr_t)buffer_data, buffer_length, &sum, sz_cap_cpus_k, NULL)))
        return NULL;

    // Convert to JavaScript BigInt and return
    napi_value js_result;
    napi_create_bigint_uint64(env, sum, &js_result);

    return js_result;
}

napi_value utf8CountAPI(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    // Get buffer info for data (zero-copy)
    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a Buffer");
        return NULL;
    }

    // Count the UTF-8 codepoints using `sz_utf8_count_best`
    sz_size_t codepoints;
    if (!check_status(env, sz_utf8_count_best((sz_cptr_t)buffer_data, buffer_length, &codepoints, sz_cap_cpus_k, NULL)))
        return NULL;

    // Convert to JavaScript BigInt and return
    napi_value js_result;
    napi_create_bigint_uint64(env, (uint64_t)codepoints, &js_result);

    return js_result;
}

napi_value utf8SeekAPI(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    // Get buffer info for data (zero-copy)
    void *buffer_data;
    size_t buffer_length;
    napi_status status = napi_get_buffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok) {
        napi_throw_error(env, NULL, "First argument must be a Buffer");
        return NULL;
    }

    // The codepoint index accepts both Number and BigInt, matching the other offset-taking exports
    int64_t codepoint_index = 0;
    napi_valuetype index_type;
    napi_typeof(env, args[1], &index_type);
    if (index_type == napi_bigint) {
        bool lossless;
        napi_get_value_bigint_int64(env, args[1], &codepoint_index, &lossless);
    }
    else {
        double as_double;
        if (napi_get_value_double(env, args[1], &as_double) != napi_ok) {
            napi_throw_error(env, NULL, "Second argument must be a number or BigInt");
            return NULL;
        }
        codepoint_index = (int64_t)as_double;
    }
    if (codepoint_index < 0) {
        napi_throw_error(env, NULL, "Codepoint index must not be negative");
        return NULL;
    }

    // Resolve the codepoint index to a byte offset, or -1 when the text is too short
    sz_cptr_t start = (sz_cptr_t)buffer_data;
    sz_cptr_t found;
    if (!check_status(env,
                      sz_utf8_seek_best(start, buffer_length, (sz_size_t)codepoint_index, &found, sz_cap_cpus_k, NULL)))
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
    napi_property_descriptor findDesc = {"indexOf", 0, indexOfAPI, 0, 0, 0, napi_default, 0};
    napi_property_descriptor findLastDesc = {"lastIndexOf", 0, findLastAPI, 0, 0, 0, napi_default, 0};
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
    napi_property_descriptor utf8UncasedFindDesc = {"utf8UncasedFind", 0, utf8UncasedFindAPI, 0, 0, 0, napi_default, 0};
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
        utf8UncasedFindDesc,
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
    };

    // Define the properties on the `exports` object
    size_t propertyCount = sizeof(properties) / sizeof(properties[0]);
    napi_define_properties(env, exports, propertyCount, properties);

    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
