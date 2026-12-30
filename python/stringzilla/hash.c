/**
 *  @file python/stringzilla/hash.c
 *  @author Ash Vardanian
 *  @date September 16, 2023
 *  @brief Byte-sums, the 64-bit hasher, SHA-256 states, and HMAC-SHA256.
 */
#include "stringzilla.h" // `sz_status_t`, `Strings`

/**
 *  @brief Points @p strings at the strings in @p texts, borrowing them in place.
 *
 *  A @c Strings is viewed in place, so its tape never leaves its buffer. Any other sequence is
 *  snapshotted into a tuple and unpacked into @p scratch, which must hold @p scratch_capacity
 *  views. The snapshot is what pins the chunks: holding the caller's list would keep the container
 *  alive while any chunk could be dropped from under its view.
 *
 *  @return A new reference pinning the strings, to outlive the kernel call, or @c NULL on failure.
 */
static PyObject *SHA256_bind_texts_(PyObject *texts, sz_strings_view_t *strings, sz_string_view_t *scratch,
                                    sz_size_t scratch_capacity) {

    if (sz_py_export_strings_as_view(texts, strings)) {
        if (strings->count > scratch_capacity) {
            PyErr_Format(PyExc_ValueError, "Expected exactly one chunk per lane, got %zu for %zu lanes", strings->count,
                         scratch_capacity);
            return NULL;
        }
        Py_INCREF(texts);
        return texts;
    }

    PyObject *snapshot = PySequence_Tuple(texts);
    if (!snapshot) {
        wrap_current_exception("Argument must be a sequence of string-like chunks");
        return NULL;
    }

    sz_size_t const count = (sz_size_t)PyTuple_Size(snapshot);
    if (count > scratch_capacity) {
        Py_DECREF(snapshot);
        PyErr_Format(PyExc_ValueError, "Expected exactly one chunk per lane, got %zu for %zu lanes", count,
                     scratch_capacity);
        return NULL;
    }
    for (sz_size_t index = 0; index != count; ++index)
        if (!sz_py_export_string_like(PyTuple_GetItem(snapshot, (Py_ssize_t)index), &scratch[index].start,
                                      &scratch[index].length)) {
            Py_DECREF(snapshot);
            wrap_current_exception("Every chunk must be string-like");
            return NULL;
        }

    sz_strings_from_string_views(scratch, count, strings);
    return snapshot;
}

/**
 *  @brief Binds a writable buffer of at least @p digests_count digests, or reports why it can't.
 *  @return Whether @p out_view was filled and must later be released.
 */
static sz_bool_t SHA256_bind_digests_(PyObject *out, sz_size_t digests_count, Py_buffer *out_view) {
    // PyBUF_CONTIG = writable + C-contiguous; rejects strided and read-only targets up front.
    if (PyObject_GetBuffer(out, out_view, PyBUF_CONTIG) != 0) return sz_false_k;
    if (out_view->itemsize != 1) {
        PyErr_SetString(PyExc_TypeError, "out must be a contiguous buffer of bytes (e.g. numpy.uint8)");
        PyBuffer_Release(out_view);
        return sz_false_k;
    }
    if ((sz_size_t)out_view->len < digests_count * STRINGZILLA_SHA256_DIGEST_LENGTH) {
        PyErr_Format(PyExc_ValueError, "out buffer holds %zd bytes, need %zu for %zu digests",
                     (Py_ssize_t)out_view->len, digests_count * STRINGZILLA_SHA256_DIGEST_LENGTH, digests_count);
        PyBuffer_Release(out_view);
        return sz_false_k;
    }
    return sz_true_k;
}

/** Packs @p digests_count digests into a list of @c bytes, in lane order. */
static PyObject *SHA256_digests_to_list_(sz_u8_t const *digests, sz_size_t digests_count) {
    PyObject *result = PyList_New((Py_ssize_t)digests_count);
    if (!result) return NULL;
    for (sz_size_t index = 0; index != digests_count; ++index) {
        PyObject *digest = PyBytes_FromStringAndSize((char const *)&digests[index * STRINGZILLA_SHA256_DIGEST_LENGTH],
                                                     STRINGZILLA_SHA256_DIGEST_LENGTH);
        if (!digest) {
            Py_DECREF(result);
            return NULL;
        }
        PyList_SetItem(result, (Py_ssize_t)index, digest);
    }
    return result;
}

Py_hash_t String_hash(String *self) {
    sz_u64_t hash = 0;
    sz_status_t const status = sz_hash_best(self->memory.start, self->memory.length, 0, &hash, sz_cap_cpus_k, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "hash()");
        return -1;
    }
    // CPython reads -1 as a raised exception
    return (Py_hash_t)hash == -1 ? -2 : (Py_hash_t)hash;
}

char const doc_like_hash[] =                                                                              //
    "Compute the hash value of the string.\n"                                                             //
    "\n"                                                                                                  //
    "This function can be called as a method on a String object or as a standalone function.\n"           //
    "Args:\n"                                                                                             //
    "  text (String or str or bytes): The string to hash, positional-only when standalone.\n"             //
    "  seed (int, optional): The seed value for hashing. Defaults to 0. Can be positional or keyword.\n"  //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  int: The hash value as an unsigned 64-bit integer. This differs from Python's\n"                   //
    "       built-in `hash()` which returns a `Py_hash_t` and may be platform-dependent.\n"               //
    "Raises:\n"                                                                                           //
    "  TypeError: If the argument is not string-like or incorrect number of arguments is provided.\n"     //
    "Signature:\n"                                                                                        //
    "  >>> def hash(text, /, seed=0, *, capabilities=None) -> int: ...";

PyObject *String_like_hash(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                           PyObject *args_names_tuple) {
    // Fast path variables
    PyObject *text_obj = NULL;
    PyObject *seed_obj = NULL;
    PyObject *capabilities_object = NULL;
    sz_string_view_t text;
    sz_u64_t seed = 0;

    // Check if this is a method call on a String instance
    int const is_member = self != NULL && PyObject_TypeCheck(self, StringType);

    // Fast argument validation
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const total_args = positional_args_count + args_names_count;
    Py_ssize_t const expected_min = is_member ? 0 : 1;
    Py_ssize_t const expected_max = expected_min + 2; // + seed + capabilities

    if (total_args < expected_min || total_args > expected_max) {
        PyErr_SetString(PyExc_TypeError, is_member ? "hash() takes 0 or 1 positional arguments"
                                                   : "hash() takes 1 or 2 positional arguments");
        return NULL;
    }

    if (positional_args_count > expected_max - 1) {
        PyErr_SetString(PyExc_TypeError, "Too many positional arguments");
        return NULL;
    }

    // Fast positional argument extraction
    if (is_member) {
        text_obj = self;
        if (positional_args_count >= 1) seed_obj = args[0];
    }
    else {
        if (positional_args_count >= 1) text_obj = args[0];
        if (positional_args_count >= 2) seed_obj = args[1];
    }

    // Fast keyword argument parsing
    if (args_names_count > 0) {
        for (Py_ssize_t i = 0; i < args_names_count; ++i) {
            PyObject *const key = PyTuple_GetItem(args_names_tuple, i);
            PyObject *const value = args[positional_args_count + i];

            if (PyUnicode_CompareWithASCIIString(key, "seed") == 0) {
                if (seed_obj) {
                    PyErr_SetString(PyExc_TypeError, "seed specified twice");
                    return NULL;
                }
                seed_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
            else {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
                return NULL;
            }
        }
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    // Validate and convert text
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }

    // Parse seed
    if (seed_obj) {
        if (!PyLong_Check(seed_obj)) {
            PyErr_SetString(PyExc_TypeError, "seed must be an integer");
            return NULL;
        }
        seed = PyLong_AsUnsignedLongLong(seed_obj);
        if (PyErr_Occurred()) return NULL;
    }

    sz_u64_t result = 0;
    sz_status_t const status = sz_hash_best(text.start, text.length, seed, &result, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "hash()");
        return NULL;
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)result);
}

char const doc_Strings_hash[] =                                                                           //
    "hash(seed=0, *, out=None, capabilities=None) -> tuple | buffer\n"                                    //
    "\n"                                                                                                  //
    "Hash every string under one seed, each equal to `sz.hash(text, seed)`, like the built-in `hash`\n"   //
    "over each but stable across runs and platforms, for group-by keys, joins and sharding.\n"            //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  seed (int, optional): The seed every string is hashed under, defaulting to 0.\n"                   //
    "  out (buffer, optional): Writable, C-contiguous buffer of 64-bit unsigned integers like\n"          //
    "    numpy.uint64 to receive the hashes with zero allocation. Defaults to None.\n"                    //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  tuple[int, ...]: One unsigned 64-bit hash per string, or `out` itself when an `out` buffer is\n"   //
    "    given.\n"                                                                                        //
    "Example:\n"                                                                                          //
    "  >>> sz.Strings(['a', 'b']).hash(7) == (sz.hash('a', 7), sz.hash('b', 7))\n"                        //
    "  True";

PyObject *Strings_hash(Strings *self, PyObject *const *args, Py_ssize_t positional_args_count,
                       PyObject *args_names_tuple) {
    if (positional_args_count > 1)
        return PyErr_Format(PyExc_TypeError, "hash() takes at most 1 positional argument, got %zd",
                            positional_args_count);
    PyObject *seed_obj = positional_args_count ? args[0] : NULL, *out_obj = NULL, *capabilities_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject **slot = PyUnicode_CompareWithASCIIString(key, "seed") == 0           ? &seed_obj
                          : PyUnicode_CompareWithASCIIString(key, "out") == 0          ? &out_obj
                          : PyUnicode_CompareWithASCIIString(key, "capabilities") == 0 ? &capabilities_object
                                                                                       : NULL;
        if (!slot) return PyErr_Format(PyExc_TypeError, "hash() got an unexpected keyword argument '%U'", key);
        if (*slot) return PyErr_Format(PyExc_TypeError, "hash() got multiple values for argument '%U'", key);
        *slot = args[positional_args_count + keyword_index];
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;
    sz_u64_t seed = 0;
    if (seed_obj) {
        if (!PyLong_Check(seed_obj)) {
            PyErr_SetString(PyExc_TypeError, "seed must be an integer");
            return NULL;
        }
        seed = PyLong_AsUnsignedLongLong(seed_obj);
        if (PyErr_Occurred()) return NULL;
    }

    sz_size_t const count = self->tape.count;
    Py_buffer out_view;
    if (out_obj == Py_None) out_obj = NULL;
    if (out_obj && sz_py_export_contiguous_buffer(out_obj, "out", PyBUF_CONTIG, (Py_ssize_t)sizeof(sz_u64_t), count,
                                                  &out_view) != 0)
        return NULL;
    sz_u64_t *hashes = out_obj ? (sz_u64_t *)out_view.buf : PyMem_New(sz_u64_t, count);
    if (!hashes) return PyErr_NoMemory();

    sz_strings_view_t strings;
    sz_strings_from_span(&self->tape, &strings);
    sz_status_t const status = sz_hash_strings_best(&strings, NULL, count, seed, hashes, capabilities, NULL);
    if (out_obj) {
        PyBuffer_Release(&out_view);
        if (status == sz_success_k) return Py_NewRef(out_obj);
        sz_py_raise_status(status, "hash()");
        return NULL;
    }
    PyObject *result = status == sz_success_k ? PyTuple_New((Py_ssize_t)count) : NULL;
    if (status != sz_success_k) sz_py_raise_status(status, "hash()");
    for (sz_size_t i = 0; result && i != count; ++i) {
        PyObject *const hash = PyLong_FromUnsignedLongLong((unsigned long long)hashes[i]);
        if (hash) PyTuple_SetItem(result, (Py_ssize_t)i, hash);
        else Py_CLEAR(result);
    }
    PyMem_Free(hashes);
    return result;
}

char const doc_hash_multiseed[] =                                                                         //
    "Hash one string under many seeds at once.\n"                                                         //
    "\n"                                                                                                  //
    "Equivalent to `tuple(hash(text, s) for s in seeds)`, but normalizes the input into AES\n"            //
    "blocks once and replays the cheap per-seed rounds - markedly faster for short strings under\n"       //
    "many seeds (feature hashing, Count-Min sketches, Bloom/cuckoo filters, MinHash/LSH).\n"              //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  text (String or str or bytes): The string to hash, positional-only when standalone.\n"             //
    "  seeds (buffer of uint64): Contiguous 64-bit seeds, e.g. numpy.uint64 array or array('Q', ...).\n"  //
    "       Plain int lists are not accepted - wrap them in array('Q', seeds) or numpy.\n"                //
    "  out (writable uint64 buffer, optional): A contiguous buffer of at least len(seeds) elements.\n"    //
    "       If given, it is filled in place and None returned; otherwise a tuple of ints is returned.\n"  //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  tuple[int, ...] | None: Tuple of 64-bit hashes, or None when writing into `out`.\n"                //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> def hash_multiseed(text, /, seeds, out=None, *, capabilities=None) -> tuple | None: ...";

PyObject *String_like_hash_multiseed(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                     PyObject *args_names_tuple) {
    int const is_member = self != NULL && PyObject_TypeCheck(self, StringType);
    PyObject *text_obj = is_member ? self : NULL;
    PyObject *seeds_obj = NULL;
    PyObject *out_obj = NULL;
    PyObject *capabilities_object = NULL;

    // Positional layout: [text if standalone], seeds, [out]
    Py_ssize_t const seeds_slot = is_member ? 0 : 1;
    if (!is_member && positional_args_count >= 1) text_obj = args[0];
    if (positional_args_count > seeds_slot) seeds_obj = args[seeds_slot];
    if (positional_args_count > seeds_slot + 1) out_obj = args[seeds_slot + 1];

    // Keyword arguments: `seeds`, `out`
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, i);
        PyObject *const value = args[positional_args_count + i];
        if (PyUnicode_CompareWithASCIIString(key, "seeds") == 0 && !seeds_obj) seeds_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) out_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) capabilities_object = value;
        else {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
            return NULL;
        }
    }

    if (!text_obj || !seeds_obj) {
        PyErr_SetString(PyExc_TypeError, "hash_multiseed() requires a text and a sequence of seeds");
        return NULL;
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    sz_string_view_t text;
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }

    // Acquire the seeds as a contiguous, read-only 64-bit buffer (e.g. NumPy uint64, array('Q'),
    // memoryview) - zero-copy, no allocation, no per-element boxing. Plain int lists are rejected.
    Py_buffer seeds_view;
    if (PyObject_GetBuffer(seeds_obj, &seeds_view, PyBUF_CONTIG_RO | PyBUF_FORMAT) != 0) return NULL;
    if (seeds_view.itemsize != (Py_ssize_t)sizeof(sz_u64_t)) {
        PyErr_SetString(PyExc_TypeError,
                        "seeds must be a contiguous buffer of 64-bit integers (e.g. numpy.uint64 or array('Q'))");
        PyBuffer_Release(&seeds_view);
        return NULL;
    }
    sz_size_t const count = (sz_size_t)(seeds_view.len / (Py_ssize_t)sizeof(sz_u64_t));
    sz_u64_t const *seeds = (sz_u64_t const *)seeds_view.buf;

    // Write the hashes into the caller buffer (zero allocation), or build a tuple via a stack scratch.
    if (out_obj && out_obj != Py_None) {
        Py_buffer out_view = {0};
        // PyBUF_CONTIG = writable + C-contiguous; rejects strided/non-contiguous targets up front.
        if (PyObject_GetBuffer(out_obj, &out_view, PyBUF_CONTIG) != 0) {
            PyBuffer_Release(&seeds_view);
            return NULL;
        }
        if ((size_t)out_view.len < (size_t)count * sizeof(sz_u64_t)) {
            PyErr_Format(PyExc_ValueError, "out buffer holds %zd bytes, need %zu for %zu seeds",
                         (Py_ssize_t)out_view.len, (size_t)count * sizeof(sz_u64_t), (size_t)count);
            PyBuffer_Release(&out_view);
            PyBuffer_Release(&seeds_view);
            return NULL;
        }
        sz_status_t const status = count ? sz_hash_multiseed_best(text.start, text.length, seeds, count,
                                                                  (sz_u64_t *)out_view.buf, capabilities, NULL)
                                         : sz_success_k;
        PyBuffer_Release(&out_view);
        PyBuffer_Release(&seeds_view);
        if (status != sz_success_k) {
            sz_py_raise_status(status, "hash_multiseed()");
            return NULL;
        }
        Py_RETURN_NONE;
    }

    PyObject *result = PyTuple_New((Py_ssize_t)count);
    if (!result) {
        PyBuffer_Release(&seeds_view);
        return NULL;
    }
    sz_u64_t scratch[256];
    for (sz_size_t offset = 0; offset < count; offset += 256) {
        sz_size_t const chunk = count - offset < 256 ? count - offset : 256;
        sz_status_t const status = sz_hash_multiseed_best(text.start, text.length, seeds + offset, chunk, scratch,
                                                          capabilities, NULL);
        if (status != sz_success_k) {
            Py_DECREF(result);
            PyBuffer_Release(&seeds_view);
            sz_py_raise_status(status, "hash_multiseed()");
            return NULL;
        }
        for (sz_size_t i = 0; i < chunk; ++i) {
            PyObject *item = PyLong_FromUnsignedLongLong((unsigned long long)scratch[i]);
            if (!item) {
                Py_DECREF(result);
                PyBuffer_Release(&seeds_view);
                return NULL;
            }
            PyTuple_SetItem(result, (Py_ssize_t)(offset + i), item);
        }
    }
    PyBuffer_Release(&seeds_view);
    return result;
}

char const doc_fill_random[] =                                                                            //
    "Fill a string-like buffer in place with pseudo-random bytes.\n"                                      //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  buffer (String or bytes-like): Writable, contiguous byte buffer (e.g., memoryview/bytearray).\n"   //
    "  nonce (int, optional): Seed ensuring reproducible output for the same inputs, defaulting to 0.\n"  //
    "  alphabet (str or bytes, optional): If provided, remaps random bytes to its characters.\n"          //
    "  start (int, optional): Starting index, defaulting to 0.\n"                                         //
    "  end (int, optional): Ending index, defaulting to len(buffer).\n"                                   //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  None: Mutates the buffer slice in place.\n"                                                        //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> buf = bytearray(16)\n"                                                                         //
    "  >>> sz.fill_random(buf)\n"                                                                         //
    "  >>> len(buf)\n"                                                                                    //
    "  16";

PyObject *String_like_fill_random(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                  PyObject *args_names_tuple) {
    int is_member = self != NULL && PyObject_TypeCheck(self, StringType);
    if (positional_args_count < !is_member || positional_args_count > !is_member + 3) {
        PyErr_SetString(PyExc_TypeError, "fill_random() expects 1 to 4 positional arguments");
        return NULL;
    }

    PyObject *buffer_obj = is_member ? self : args[0];
    PyObject *nonce_obj = positional_args_count > !is_member ? args[!is_member] : NULL;
    PyObject *start_obj = positional_args_count > !is_member + 1 ? args[!is_member + 1] : NULL;
    PyObject *end_obj = positional_args_count > !is_member + 2 ? args[!is_member + 2] : NULL;
    PyObject *alphabet_obj = NULL, *capabilities_object = NULL;

    // Optional keyword arguments
    if (args_names_tuple) {
        Py_ssize_t kw_count = PyTuple_Size(args_names_tuple);
        for (Py_ssize_t i = 0; i < kw_count; ++i) {
            PyObject *key = PyTuple_GetItem(args_names_tuple, i);
            PyObject *value = args[positional_args_count + i];
            if (PyUnicode_CompareWithASCIIString(key, "nonce") == 0 && !nonce_obj) nonce_obj = value;
            else if (PyUnicode_CompareWithASCIIString(key, "alphabet") == 0 && !alphabet_obj) alphabet_obj = value;
            else if (PyUnicode_CompareWithASCIIString(key, "start") == 0 && !start_obj) start_obj = value;
            else if (PyUnicode_CompareWithASCIIString(key, "end") == 0 && !end_obj) end_obj = value;
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) capabilities_object = value;
            else {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
                return NULL;
            }
        }
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    // Parse start/end
    Py_ssize_t start = 0, end = PY_SSIZE_T_MAX;
    if (start_obj && ((start = PyLong_AsSsize_t(start_obj)) == -1 && PyErr_Occurred())) {
        PyErr_SetString(PyExc_TypeError, "start must be an integer");
        return NULL;
    }
    if (end_obj && ((end = PyLong_AsSsize_t(end_obj)) == -1 && PyErr_Occurred())) {
        PyErr_SetString(PyExc_TypeError, "end must be an integer");
        return NULL;
    }

    // Parse nonce
    sz_u64_t nonce = 0;
    if (nonce_obj) {
        if (!PyLong_Check(nonce_obj)) {
            PyErr_SetString(PyExc_TypeError, "nonce must be an integer");
            return NULL;
        }
        nonce = PyLong_AsUnsignedLongLong(nonce_obj);
        if (PyErr_Occurred()) return NULL;
    }

    // Parse alphabet
    sz_string_view_t alphabet;
    if (alphabet_obj) {
        if (!sz_py_export_string_like(alphabet_obj, &alphabet.start, &alphabet.length)) {
            wrap_current_exception("alphabet must be string-like");
            return NULL;
        }
        if (alphabet.length == 0) {
            PyErr_SetString(PyExc_ValueError, "alphabet must not be empty");
            return NULL;
        }
    }

    // Export buffer and clamp range
    sz_string_view_t buf;
    if (!sz_py_export_string_like(buffer_obj, &buf.start, &buf.length)) {
        wrap_current_exception("First argument must be string-like");
        return NULL;
    }

    if (sz_py_is_mutable(buffer_obj) == sz_false_k) return NULL;

    if (start < 0 || (end != PY_SSIZE_T_MAX && end < 0)) {
        PyErr_SetString(PyExc_ValueError, "start/end must be non-negative");
        return NULL;
    }

    if ((sz_size_t)start > buf.length) {
        Py_RETURN_NONE; // nothing to do
    }

    buf.start += start;
    buf.length -= start;
    if (end != PY_SSIZE_T_MAX) {
        sz_size_t window_length = end >= start ? (sz_size_t)(end - start) : 0; // Inverted window fills nothing
        if (window_length < buf.length) buf.length = window_length;
    }

    sz_status_t status = sz_fill_random_best((sz_ptr_t)buf.start, buf.length, nonce, capabilities, NULL);
    if (alphabet_obj && status == sz_success_k) {
        sz_align_(64) char look_up_table[256];
        for (int i = 0; i < 256; ++i) look_up_table[i] = alphabet.start[i % alphabet.length];
        status = sz_py_lookup((sz_ptr_t)buf.start, buf.start, buf.length, look_up_table, capabilities);
    }
    if (status != sz_success_k) {
        sz_py_raise_status(status, "fill_random()");
        return NULL;
    }
    Py_RETURN_NONE;
}

char const doc_random[] =                                                                                //
    "random(length, *, nonce=0, alphabet=None, capabilities=None) -> bytes\n\n"                          //
    "Generate pseudo-random bytes, the same for the same `nonce`, optionally remapped to an alphabet.\n" //
    "They are noise for tests and sampling; take keys and cipher nonces from `secrets.token_bytes`.\n"   //
    "If alphabet is provided, each byte is mapped to alphabet[b % len(alphabet)].\n"                     //
    "Capabilities default to the CPU's enabled ones.\n"                                                  //
    "\n"                                                                                                 //
    "Example:\n"                                                                                         //
    "  >>> len(sz.random(16))\n"                                                                         //
    "  16";

PyObject *module_random(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                        PyObject *args_names_tuple) {
    sz_unused_(self);
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_SetString(PyExc_TypeError, "random() expects 1 or 2 positional arguments");
        return NULL;
    }
    PyObject *length_obj = args[0];
    PyObject *nonce_obj = positional_args_count > 1 ? args[1] : NULL;
    PyObject *alphabet_obj = NULL, *capabilities_object = NULL;

    if (args_names_tuple) {
        Py_ssize_t kw_count = PyTuple_Size(args_names_tuple);
        for (Py_ssize_t i = 0; i < kw_count; ++i) {
            PyObject *key = PyTuple_GetItem(args_names_tuple, i);
            PyObject *value = args[positional_args_count + i];
            if (PyUnicode_CompareWithASCIIString(key, "nonce") == 0 && !nonce_obj) nonce_obj = value;
            else if (PyUnicode_CompareWithASCIIString(key, "alphabet") == 0 && !alphabet_obj) alphabet_obj = value;
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) capabilities_object = value;
            else {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
                return NULL;
            }
        }
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    if (!PyLong_Check(length_obj)) {
        PyErr_SetString(PyExc_TypeError, "length must be an integer");
        return NULL;
    }
    Py_ssize_t signed_length = PyLong_AsSsize_t(length_obj);
    if (signed_length == -1 && PyErr_Occurred()) return NULL;
    if (signed_length < 0) {
        PyErr_SetString(PyExc_ValueError, "length must be non-negative");
        return NULL;
    }
    sz_size_t length = (sz_size_t)signed_length;

    sz_u64_t nonce = 0;
    if (nonce_obj) {
        if (!PyLong_Check(nonce_obj)) {
            PyErr_SetString(PyExc_TypeError, "nonce must be an integer");
            return NULL;
        }
        nonce = PyLong_AsUnsignedLongLong(nonce_obj);
        if (PyErr_Occurred()) return NULL;
    }

    PyObject *bytes_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)length);
    if (!bytes_obj) {
        PyErr_SetString(PyExc_MemoryError, "Unable to allocate random bytes");
        return NULL;
    }
    if (length > 0) {
        sz_ptr_t buffer = (sz_ptr_t)PyBytes_AsString(bytes_obj);
        sz_status_t const status = sz_fill_random_best(buffer, length, nonce, capabilities, NULL);
        if (status != sz_success_k) {
            Py_DECREF(bytes_obj);
            sz_py_raise_status(status, "random()");
            return NULL;
        }
    }

    if (!alphabet_obj || length == 0) return bytes_obj;

    sz_string_view_t alphabet;
    if (!sz_py_export_string_like(alphabet_obj, &alphabet.start, &alphabet.length)) {
        Py_DECREF(bytes_obj);
        wrap_current_exception("alphabet must be string-like");
        return NULL;
    }
    if (alphabet.length == 0) {
        Py_DECREF(bytes_obj);
        PyErr_SetString(PyExc_ValueError, "alphabet must not be empty");
        return NULL;
    }

    sz_align_(64) char look_up_table[256];
    for (int i = 0; i < 256; ++i) look_up_table[i] = alphabet.start[i % alphabet.length];
    sz_ptr_t buf_ptr = (sz_ptr_t)PyBytes_AsString(bytes_obj);
    sz_status_t const status = sz_py_lookup(buf_ptr, buf_ptr, length, look_up_table, capabilities);
    if (status != sz_success_k) {
        Py_DECREF(bytes_obj);
        sz_py_raise_status(status, "random()");
        return NULL;
    }
    return bytes_obj;
}

char const doc_like_bytesum[] =                                                                           //
    "Compute the checksum of individual byte values in a string.\n"                                       //
    "\n"                                                                                                  //
    "This function can be called as a method on a String object or as a standalone function.\n"           //
    "Args:\n"                                                                                             //
    "  text (String or str or bytes): The string to hash.\n"                                              //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  int: The checksum of individual byte values in a string.\n"                                        //
    "Raises:\n"                                                                                           //
    "  TypeError: If the argument is not string-like or incorrect number of arguments is provided.\n"     //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> sz.bytesum('abc')\n"                                                                           //
    "  294";

PyObject *String_like_bytesum(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                              PyObject *args_names_tuple) {
    // Check minimum arguments
    int is_member = self != NULL && PyObject_TypeCheck(self, StringType);
    if (positional_args_count < !is_member || positional_args_count > !is_member + 1) {
        PyErr_SetString(PyExc_TypeError, "bytesum() expects exactly one positional argument");
        return NULL;
    }
    PyObject *capabilities_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, i);
        if (PyUnicode_CompareWithASCIIString(key, "capabilities") != 0) {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
            return NULL;
        }
        capabilities_object = args[positional_args_count + i];
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    PyObject *text_obj = is_member ? self : args[0];
    sz_string_view_t text;

    // Validate and convert `text`
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }

    sz_u64_t result = 0;
    sz_status_t const status = sz_bytesum_best(text.start, text.length, &result, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "bytesum()");
        return NULL;
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)result);
}

char const doc_like_sha256[] =                                                                            //
    "Compute SHA256 cryptographic hash of the input data.\n"                                              //
    "\n"                                                                                                  //
    "This function can be called as a method on a String object or as a standalone function.\n"           //
    "Args:\n"                                                                                             //
    "  text (String or str or bytes): The input data to hash.\n"                                          //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  bytes: The 32-byte (256-bit) SHA256 digest.\n"                                                     //
    "Raises:\n"                                                                                           //
    "  TypeError: If the argument is not string-like or incorrect number of arguments is provided.\n"     //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> digest = sz.String('abc').sha256().hex()\n"                                                    //
    "  >>> digest[:8]\n"                                                                                  //
    "  'ba7816bf'";

PyObject *String_like_sha256(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                             PyObject *args_names_tuple) {
    // Check minimum arguments
    int is_member = self != NULL && PyObject_TypeCheck(self, StringType);
    if (positional_args_count < !is_member || positional_args_count > !is_member + 1) {
        PyErr_SetString(PyExc_TypeError, "sha256() expects exactly one positional argument");
        return NULL;
    }
    PyObject *capabilities_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, i);
        if (PyUnicode_CompareWithASCIIString(key, "capabilities") != 0) {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
            return NULL;
        }
        capabilities_object = args[positional_args_count + i];
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    PyObject *text_obj = is_member ? self : args[0];
    sz_string_view_t text;

    // Validate and convert `text`
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }

    sz_sha256_state_t state;
    sz_u8_t digest[32];
    sz_status_t status = sz_sha256_state_init_best(&state, capabilities, NULL);
    if (status == sz_success_k)
        status = sz_sha256_state_update_best(&state, text.start, text.length, capabilities, NULL);
    if (status == sz_success_k) status = sz_sha256_state_digest_best(&state, digest, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "sha256()");
        return NULL;
    }
    return PyBytes_FromStringAndSize((char const *)digest, 32);
}

/**
 *  @brief Primes @p inner and @p outer with the HMAC key pads, per FIPS 198-1.
 *
 *  The message enters only the inner hash, as the suffix of the ipad block, so authenticating many
 *  messages under one key is just as lane-parallel as digesting them: prime once, broadcast into
 *  every lane, and pay for the key again only in the outer wrap.
 */
static sz_status_t Hmac_prime_(sz_sha256_state_t *inner, sz_sha256_state_t *outer, sz_cptr_t key, sz_size_t key_length,
                               sz_capability_t capabilities) {

    // Keys longer than one block are replaced by their digest; shorter ones are zero-padded.
    sz_u8_t key_pad[STRINGZILLA_SHA256_BLOCK_LENGTH] = {0};
    sz_status_t status = sz_success_k;
    if (key_length > STRINGZILLA_SHA256_BLOCK_LENGTH) {
        sz_sha256_state_t key_state;
        status = sz_sha256_state_init_best(&key_state, capabilities, NULL);
        if (status == sz_success_k)
            status = sz_sha256_state_update_best(&key_state, key, key_length, capabilities, NULL);
        if (status == sz_success_k) status = sz_sha256_state_digest_best(&key_state, key_pad, capabilities, NULL);
    }
    else { memcpy(key_pad, key, key_length); }

    sz_u8_t block[STRINGZILLA_SHA256_BLOCK_LENGTH];
    if (status == sz_success_k) status = sz_sha256_state_init_best(inner, capabilities, NULL);
    for (sz_size_t byte_index = 0; byte_index != STRINGZILLA_SHA256_BLOCK_LENGTH; ++byte_index)
        block[byte_index] = key_pad[byte_index] ^ 0x36;
    if (status == sz_success_k)
        status = sz_sha256_state_update_best(inner, (sz_cptr_t)block, STRINGZILLA_SHA256_BLOCK_LENGTH, capabilities,
                                             NULL);

    if (status == sz_success_k) status = sz_sha256_state_init_best(outer, capabilities, NULL);
    for (sz_size_t byte_index = 0; byte_index != STRINGZILLA_SHA256_BLOCK_LENGTH; ++byte_index)
        block[byte_index] = key_pad[byte_index] ^ 0x5c;
    if (status == sz_success_k)
        status = sz_sha256_state_update_best(outer, (sz_cptr_t)block, STRINGZILLA_SHA256_BLOCK_LENGTH, capabilities,
                                             NULL);

    // The pads are derived from the secret, so don't leave them on the stack for the next frame.
    sz_py_wipe_bytes(key_pad, sizeof(key_pad)), sz_py_wipe_bytes(block, sizeof(block));
    return status;
}

/**
 *  @brief Wraps @p inner's digest with the primed @p outer state, completing one tag.
 *  @note Consumes neither state, so a caller can take an interim tag and keep streaming.
 */
static sz_status_t Hmac_digest_one_(sz_sha256_state_t const *inner, sz_sha256_state_t const *outer, sz_u8_t *digest,
                                    sz_capability_t capabilities) {
    sz_u8_t inner_digest[STRINGZILLA_SHA256_DIGEST_LENGTH];
    sz_sha256_state_t wrapping = *outer;
    sz_status_t status = sz_sha256_state_digest_best(inner, inner_digest, capabilities, NULL);
    if (status == sz_success_k)
        status = sz_sha256_state_update_best(&wrapping, (sz_cptr_t)inner_digest, STRINGZILLA_SHA256_DIGEST_LENGTH,
                                             capabilities, NULL);
    if (status == sz_success_k) status = sz_sha256_state_digest_best(&wrapping, digest, capabilities, NULL);
    return status;
}

/**
 *  @brief Authenticates @p texts under one key, writing one tag per message into @p digests.
 *
 *  Runs the message pass and the outer wrap through the same lane-parallel kernels, reusing
 *  @p states for both so the wrap costs no extra allocation.
 *
 *  @param[out] states Scratch of at least `texts->count` states.
 *  @param[out] views Scratch of at least `texts->count` views, reused for the inner digests.
 *  @note Runs with the GIL released, so it must touch no Python object.
 */
static sz_status_t Hmac_digest_many_(sz_strings_view_t const *texts, sz_sha256_state_t const *inner,
                                     sz_sha256_state_t const *outer, sz_sha256_state_t *states, sz_string_view_t *views,
                                     sz_u8_t *digests, sz_capability_t capabilities) {

    sz_size_t const count = texts->count;
    for (sz_size_t index = 0; index != count; ++index) states[index] = *inner;
    sz_status_t status = sz_sha256_multistate_update_best(states, texts, capabilities, NULL);
    if (status == sz_success_k) status = sz_sha256_multistate_digest_best(states, count, digests, capabilities, NULL);
    if (status != sz_success_k) return status;

    for (sz_size_t index = 0; index != count; ++index)
        states[index] = *outer, views[index].start = (sz_cptr_t)&digests[index * STRINGZILLA_SHA256_DIGEST_LENGTH],
        views[index].length = STRINGZILLA_SHA256_DIGEST_LENGTH;

    sz_strings_view_t inner_digests;
    sz_strings_from_string_views(views, count, &inner_digests);
    status = sz_sha256_multistate_update_best(states, &inner_digests, capabilities, NULL);

    // Safe to overwrite in place: every inner digest has already been absorbed into its lane.
    if (status == sz_success_k) status = sz_sha256_multistate_digest_best(states, count, digests, capabilities, NULL);
    return status;
}

char const doc_hmac_sha256[] =                                                                            //
    "hmac_sha256(key, message, out=None, *, capabilities=None) -> bytes | list[bytes] | buffer\n"         //
    "\n"                                                                                                  //
    "Compute the HMAC-SHA256 authentication code of one message, or of many under one key.\n"             //
    "\n"                                                                                                  //
    "Authenticating one message is a serial dependency chain no instruction set can speed up, but\n"      //
    "independent messages compress in parallel lanes: sixteen at a time on AVX-512, eight on\n"           //
    "AVX2. Pass a Strings of messages - a batch of tokens or requests sharing a secret - and both\n"      //
    "the message pass and the outer wrap run lane-parallel.\n"                                            //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  key (str | bytes): The secret key.\n"                                                              //
    "  message (str | bytes | Strings | sequence): One message, or many to authenticate together.\n"      //
    "  out (buffer, optional): Writable, C-contiguous buffer of bytes holding at least 32 per\n"          //
    "       message - a `(len(message), 32)` numpy.uint8 matrix receives one tag per row with\n"          //
    "       zero allocation. Defaults to None.\n"                                                         //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  bytes: The 32-byte tag, for a single string-like message.\n"                                       //
    "  list[bytes]: One tag per message, in order, for a collection.\n"                                   //
    "  buffer: `out` itself, when an output buffer is given.\n"                                           //
    "Example:\n"                                                                                          //
    "  >>> len(sz.hmac_sha256(b'key', b'message'))\n"                                                     //
    "  32\n"                                                                                              //
    "  >>> sz.hmac_sha256(b'key', sz.Strings(['a', 'b'])) == [\n"                                         //
    "  ...     sz.hmac_sha256(b'key', b'a'), sz.hmac_sha256(b'key', b'b')]\n"                             //
    "  True";

PyObject *hmac_sha256(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                      PyObject *args_names_tuple) {
    sz_unused_(self);
    PyObject *key_obj = NULL, *message_obj = NULL, *out_obj = NULL, *capabilities_object = NULL;
    if (positional_args_count > 3) {
        PyErr_SetString(PyExc_TypeError, "hmac_sha256() takes at most three positional arguments");
        return NULL;
    }
    if (positional_args_count >= 1) key_obj = args[0];
    if (positional_args_count >= 2) message_obj = args[1];
    if (positional_args_count == 3) out_obj = args[2];

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *const name = PyTuple_GetItem(args_names_tuple, i);
        PyObject *const value = args[positional_args_count + i];
        // Letting a duplicate silently win would pick a key the caller did not intend, so reject it.
        if (PyUnicode_CompareWithASCIIString(name, "key") == 0) {
            if (key_obj) {
                PyErr_SetString(PyExc_TypeError, "key specified twice");
                return NULL;
            }
            key_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "message") == 0) {
            if (message_obj) {
                PyErr_SetString(PyExc_TypeError, "message specified twice");
                return NULL;
            }
            message_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "out") == 0) {
            if (out_obj) {
                PyErr_SetString(PyExc_TypeError, "out specified twice");
                return NULL;
            }
            out_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) { capabilities_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", name);
            return NULL;
        }
    }

    // Validate all required arguments are provided
    if (!key_obj || !message_obj) {
        PyErr_SetString(PyExc_TypeError, "hmac_sha256() missing required arguments");
        return NULL;
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    sz_string_view_t key;
    if (!sz_py_export_string_like(key_obj, &key.start, &key.length)) {
        wrap_current_exception("Key must be string-like");
        return NULL;
    }
    if (out_obj == Py_None) out_obj = NULL;

    // A string-like message is one message; anything else is a collection of them.
    sz_string_view_t message;
    if (sz_py_export_string_like(message_obj, &message.start, &message.length)) {
        Py_buffer out_view = {0};
        if (out_obj && !SHA256_bind_digests_(out_obj, 1, &out_view)) return NULL;

        sz_sha256_state_t inner_state, outer_state;
        sz_u8_t digest[STRINGZILLA_SHA256_DIGEST_LENGTH];
        sz_status_t status = Hmac_prime_(&inner_state, &outer_state, key.start, key.length, capabilities);
        if (status == sz_success_k)
            status = sz_sha256_state_update_best(&inner_state, message.start, message.length, capabilities, NULL);
        if (status == sz_success_k)
            status = Hmac_digest_one_(&inner_state, &outer_state, out_obj ? (sz_u8_t *)out_view.buf : digest,
                                      capabilities);
        if (status != sz_success_k) {
            if (out_obj) PyBuffer_Release(&out_view);
            sz_py_raise_status(status, "hmac_sha256()");
            return NULL;
        }

        if (!out_obj) return PyBytes_FromStringAndSize((char const *)digest, STRINGZILLA_SHA256_DIGEST_LENGTH);
        PyBuffer_Release(&out_view);
        Py_INCREF(out_obj);
        return out_obj;
    }
    PyErr_Clear();

    Py_ssize_t const messages_count = PyObject_Size(message_obj);
    if (messages_count < 0) {
        PyErr_SetString(PyExc_TypeError, "Message must be string-like or a sequence of string-like messages");
        return NULL;
    }

    sz_string_view_t *views = NULL;
    sz_sha256_state_t *states = NULL;
    if (messages_count) {
        views = (sz_string_view_t *)malloc((size_t)messages_count * sizeof(sz_string_view_t));
        states = (sz_sha256_state_t *)malloc((size_t)messages_count * sizeof(sz_sha256_state_t));
        if (!views || !states) {
            free(views), free(states);
            return PyErr_NoMemory();
        }
    }

    sz_strings_view_t texts;
    PyObject *pin = SHA256_bind_texts_(message_obj, &texts, views, (sz_size_t)messages_count);
    if (!pin) {
        free(views), free(states);
        return NULL;
    }

    Py_buffer out_view = {0};
    if (out_obj && !SHA256_bind_digests_(out_obj, texts.count, &out_view)) {
        Py_DECREF(pin);
        free(views), free(states);
        return NULL;
    }

    sz_u8_t *digests = NULL;
    if (out_obj) { digests = (sz_u8_t *)out_view.buf; }
    else if (texts.count) {
        digests = (sz_u8_t *)malloc((size_t)texts.count * STRINGZILLA_SHA256_DIGEST_LENGTH);
        if (!digests) {
            Py_DECREF(pin);
            free(views), free(states);
            return PyErr_NoMemory();
        }
    }

    sz_status_t status = sz_success_k;
    if (texts.count) {
        // The `Strings` fast path leaves `views` empty, so materialize the spans the wrap reuses.
        for (sz_size_t index = 0; index < texts.count;) index += sz_strings_get_block_(&texts, index, views + index);
        sz_strings_from_string_views(views, texts.count, &texts);

        sz_sha256_state_t inner_state, outer_state;
        status = Hmac_prime_(&inner_state, &outer_state, key.start, key.length, capabilities);
        if (status == sz_success_k) {
            Py_BEGIN_ALLOW_THREADS;
            status = Hmac_digest_many_(&texts, &inner_state, &outer_state, states, views, digests, capabilities);
            Py_END_ALLOW_THREADS;
        }
    }

    sz_size_t const digests_count = texts.count;
    Py_DECREF(pin);
    free(views), free(states);
    if (status != sz_success_k) {
        if (out_obj) PyBuffer_Release(&out_view);
        else free(digests);
        sz_py_raise_status(status, "hmac_sha256()");
        return NULL;
    }
    if (out_obj) {
        PyBuffer_Release(&out_view);
        Py_INCREF(out_obj);
        return out_obj;
    }
    PyObject *result = SHA256_digests_to_list_(digests, digests_count);
    free(digests);
    return result;
}

typedef struct {
    PyObject ob_base;
    sz_hash_state_t state;
    sz_u64_t seed;
} Hasher;

static void Hasher_dealloc(Hasher *self) { sz_py_free_(self); }

static PyObject *Hasher_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args);
    sz_unused_(kwds);
    Hasher *self = (Hasher *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    self->seed = 0;
    sz_status_t const status = sz_hash_state_init_best(&self->state, self->seed, sz_cap_cpus_k, NULL);
    if (status != sz_success_k) {
        Py_DECREF(self);
        sz_py_raise_status(status, "Hasher()");
        return NULL;
    }
    return (PyObject *)self;
}

static int Hasher_init(Hasher *self, PyObject *args, PyObject *kwargs) {
    // Positional seed
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "Hasher() takes at most 1 positional argument");
        return -1;
    }
    PyObject *seed_obj = nargs == 1 ? PyTuple_GetItem(args, 0) : NULL;
    PyObject *capabilities_object = NULL;
    // Keyword seed
    if (kwargs) {
        PyObject *kw_seed = PyDict_GetItemString(kwargs, "seed");
        if (kw_seed) {
            if (seed_obj) {
                PyErr_SetString(PyExc_TypeError, "seed specified twice");
                return -1;
            }
            seed_obj = kw_seed;
        }
        capabilities_object = PyDict_GetItemString(kwargs, "capabilities");
        // Check for unexpected kwargs
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(kwargs, &pos, &key, &value)) {
            if (PyUnicode_CompareWithASCIIString(key, "seed") != 0 &&
                PyUnicode_CompareWithASCIIString(key, "capabilities") != 0) {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
                return -1;
            }
        }
    }
    unsigned long long seed = 0ULL;
    if (seed_obj) {
        if (!PyLong_Check(seed_obj)) {
            PyErr_SetString(PyExc_TypeError, "seed must be an integer");
            return -1;
        }
        seed = PyLong_AsUnsignedLongLong(seed_obj);
        if (PyErr_Occurred()) return -1;
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return -1;
    self->seed = (sz_u64_t)seed;
    sz_status_t const status = sz_hash_state_init_best(&self->state, self->seed, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "Hasher()");
        return -1;
    }
    return 0;
}

static PyObject *Hasher_update(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                               PyObject *args_names_tuple) {
    Hasher *self = (Hasher *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "update", &capabilities))
        return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(args[0], &text.start, &text.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }
    sz_status_t const status = sz_hash_state_update_best(&self->state, text.start, text.length, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "update()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *Hasher_digest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                               PyObject *args_names_tuple) {
    Hasher *self = (Hasher *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "digest", &capabilities))
        return NULL;
    sz_u64_t hash = 0;
    sz_status_t const status = sz_hash_state_digest_best(&self->state, &hash, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "digest()");
        return NULL;
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)hash);
}

static PyObject *Hasher_hexdigest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                  PyObject *args_names_tuple) {
    Hasher *self = (Hasher *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "hexdigest", &capabilities))
        return NULL;
    sz_u64_t hash = 0;
    sz_status_t const status = sz_hash_state_digest_best(&self->state, &hash, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "hexdigest()");
        return NULL;
    }
    char buf[17]; // lowercase, zero-padded 16 hex digits
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)hash);
    return PyUnicode_FromString(buf);
}

static PyObject *Hasher_reset(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                              PyObject *args_names_tuple) {
    Hasher *self = (Hasher *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "reset", &capabilities))
        return NULL;
    sz_status_t const status = sz_hash_state_init_best(&self->state, self->seed, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "reset()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static char const doc_Hasher[] =                                                                  //
    "Hasher(seed=0, *, capabilities=None)\n"                                                      //
    "\n"                                                                                          //
    "Incremental, AES-accelerated hasher producing the same 64-bit value as `sz.hash`.\n"         //
    "Feed data in chunks with `update()`, read the digest, and reuse the object via `reset()`.\n" //
    "\n"                                                                                          //
    "Args:\n"                                                                                     //
    "  seed (int, optional): 64-bit seed mixed into the initial state. Defaults to 0.\n"          //
    "  capabilities (Capability, optional): Capabilities to seed the state with, defaulting to\n" //
    "    the CPU's enabled ones; every method takes its own, as the hasher keeps none.\n"         //
    "Example:\n"                                                                                  //
    "  >>> h = sz.Hasher()\n"                                                                     //
    "  >>> _ = h.update(b'hello').update(b' world')\n"                                            //
    "  >>> h.digest() == sz.hash(b'hello world')\n"                                               //
    "  True";

static char const doc_Hasher_update[] =                                          //
    "update(data, *, capabilities=None) -> Hasher\n"                             //
    "\n"                                                                         //
    "Absorb more bytes into the running hash and return self for chaining.\n"    //
    "\n"                                                                         //
    "Args:\n"                                                                    //
    "  data (str | bytes): Chunk to mix into the state.\n"                       //
    "Returns:\n"                                                                 //
    "  Hasher: The same object, enabling `h.update(a).update(b)`.\n"             //
    "Example:\n"                                                                 //
    "  >>> sz.Hasher().update(b'ab').update(b'c').digest() == sz.hash(b'abc')\n" //
    "  True";

static char const doc_Hasher_digest[] =                                                //
    "digest(*, capabilities=None) -> int\n"                                            //
    "\n"                                                                               //
    "Return the current hash as an unsigned 64-bit integer without consuming state.\n" //
    "\n"                                                                               //
    "Returns:\n"                                                                       //
    "  int: Hash of all data absorbed so far.\n"                                       //
    "Example:\n"                                                                       //
    "  >>> isinstance(sz.Hasher().update(b'x').digest(), int)\n"                       //
    "  True";

static char const doc_Hasher_hexdigest[] =                              //
    "hexdigest(*, capabilities=None) -> str\n"                          //
    "\n"                                                                //
    "Return the current hash as a 16-character lowercase hex string.\n" //
    "\n"                                                                //
    "Returns:\n"                                                        //
    "  str: Zero-padded 16-digit hex of the 64-bit hash.\n"             //
    "Example:\n"                                                        //
    "  >>> len(sz.Hasher().hexdigest())\n"                              //
    "  16";

static char const doc_Hasher_reset[] =                       //
    "reset(*, capabilities=None) -> Hasher\n"                //
    "\n"                                                     //
    "Reset the state to the initial seed and return self.\n" //
    "\n"                                                     //
    "Returns:\n"                                             //
    "  Hasher: The same object, emptied and reusable.\n"     //
    "Example:\n"                                             //
    "  >>> h = sz.Hasher().update(b'data').reset()\n"        //
    "  >>> h.digest() == sz.Hasher().digest()\n"             //
    "  True";

static PyMethodDef Hasher_methods[] = {
    {"update", (PyCFunction)Hasher_update, STRINGZILLA_METHOD_FLAGS, doc_Hasher_update},          //
    {"digest", (PyCFunction)Hasher_digest, STRINGZILLA_METHOD_FLAGS, doc_Hasher_digest},          //
    {"hexdigest", (PyCFunction)Hasher_hexdigest, STRINGZILLA_METHOD_FLAGS, doc_Hasher_hexdigest}, //
    {"reset", (PyCFunction)Hasher_reset, STRINGZILLA_METHOD_FLAGS, doc_Hasher_reset},             //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *HasherType;

static PyType_Slot HasherType_slots[] = {
    {Py_tp_doc, (void *)doc_Hasher},         {Py_tp_new, (void *)Hasher_new},         {Py_tp_init, (void *)Hasher_init},
    {Py_tp_dealloc, (void *)Hasher_dealloc}, {Py_tp_methods, (void *)Hasher_methods}, {0, NULL},
};

PyType_Spec HasherType_spec = {
    .name = "stringzilla.Hasher",
    .basicsize = sizeof(Hasher),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = HasherType_slots,
};

typedef struct {
    PyObject ob_base;
    sz_sha256_state_t state;
} SHA256;

static void SHA256_dealloc(SHA256 *self) { sz_py_free_(self); }

static PyObject *SHA256_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args), sz_unused_(kwds);
    SHA256 *self = (SHA256 *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    sz_status_t const status = sz_sha256_state_init_best(&self->state, sz_cap_cpus_k, NULL);
    if (status != sz_success_k) {
        Py_DECREF(self);
        sz_py_raise_status(status, "SHA256()");
        return NULL;
    }
    return (PyObject *)self;
}

static int SHA256_init(SHA256 *self, PyObject *args, PyObject *kwargs) {
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 0) {
        PyErr_SetString(PyExc_TypeError, "SHA256() takes no positional arguments");
        return -1;
    }
    PyObject *capabilities_object = NULL;
    if (kwargs) {
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(kwargs, &pos, &key, &value)) {
            if (PyUnicode_CompareWithASCIIString(key, "capabilities") != 0) {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
                return -1;
            }
            capabilities_object = value;
        }
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return -1;
    sz_status_t const status = sz_sha256_state_init_best(&self->state, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "SHA256()");
        return -1;
    }
    return 0;
}

static PyObject *SHA256_update(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                               PyObject *args_names_tuple) {
    SHA256 *self = (SHA256 *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "update", &capabilities))
        return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(args[0], &text.start, &text.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }
    sz_status_t const status = sz_sha256_state_update_best(&self->state, text.start, text.length, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "update()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *SHA256_digest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                               PyObject *args_names_tuple) {
    SHA256 *self = (SHA256 *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "digest", &capabilities))
        return NULL;
    sz_u8_t digest[32];
    sz_status_t const status = sz_sha256_state_digest_best(&self->state, digest, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "digest()");
        return NULL;
    }
    return PyBytes_FromStringAndSize((char const *)digest, 32);
}

static PyObject *SHA256_hexdigest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                  PyObject *args_names_tuple) {
    SHA256 *self = (SHA256 *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "hexdigest", &capabilities))
        return NULL;
    sz_u8_t digest[32];
    sz_status_t const status = sz_sha256_state_digest_best(&self->state, digest, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "hexdigest()");
        return NULL;
    }
    char buf[65]; // 64 hex digits + null terminator
    for (int i = 0; i < 32; ++i) snprintf(buf + i * 2, 3, "%02x", digest[i]);
    return PyUnicode_FromString(buf);
}

static PyObject *SHA256_reset(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                              PyObject *args_names_tuple) {
    SHA256 *self = (SHA256 *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "reset", &capabilities))
        return NULL;
    sz_status_t const status = sz_sha256_state_init_best(&self->state, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "reset()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *SHA256_copy(PyObject *self_obj, PyObject *noargs) {
    sz_unused_(noargs);
    SHA256 *self = (SHA256 *)self_obj;
    SHA256 *copy = (SHA256 *)SHA256_new(SHA256Type, NULL, NULL);
    if (!copy) return NULL;
    copy->state = self->state;
    return (PyObject *)copy;
}

static char const doc_SHA256[] =                                                             //
    "SHA256(*, capabilities=None)\n"                                                         //
    "\n"                                                                                     //
    "Incremental SHA-256 hasher with a hashlib-compatible interface, hardware-accelerated\n" //
    "where available. Feed data with `update()`, then read `digest()` or `hexdigest()`.\n"   //
    "Its `capabilities=` and every method's default to the CPU's enabled ones.\n"            //
    "\n"                                                                                     //
    "Example:\n"                                                                             //
    "  >>> import hashlib\n"                                                                 //
    "  >>> sz.SHA256().update(b'abc').hexdigest() == hashlib.sha256(b'abc').hexdigest()\n"   //
    "  True";

static char const doc_SHA256_update[] =                                                //
    "update(data, *, capabilities=None) -> SHA256\n"                                   //
    "\n"                                                                               //
    "Absorb more bytes into the running SHA-256 state and return self for chaining.\n" //
    "\n"                                                                               //
    "Args:\n"                                                                          //
    "  data (str | bytes): Chunk to mix into the state.\n"                             //
    "Returns:\n"                                                                       //
    "  SHA256: The same object, enabling `h.update(a).update(b)`.\n"                   //
    "Example:\n"                                                                       //
    "  >>> hexdigest = sz.SHA256().update(b'a').update(b'bc').hexdigest()\n"           //
    "  >>> hexdigest[:8]\n"                                                            //
    "  'ba7816bf'";

static char const doc_SHA256_digest[] =                                    //
    "digest(*, capabilities=None) -> bytes\n"                              //
    "\n"                                                                   //
    "Return the current 32-byte SHA-256 digest without consuming state.\n" //
    "\n"                                                                   //
    "Returns:\n"                                                           //
    "  bytes: The 32-byte digest.\n"                                       //
    "Example:\n"                                                           //
    "  >>> len(sz.SHA256().update(b'abc').digest())\n"                     //
    "  32";

static char const doc_SHA256_hexdigest[] =                                                 //
    "hexdigest(*, capabilities=None) -> str\n"                                             //
    "\n"                                                                                   //
    "Return the current SHA-256 digest as a 64-character lowercase hex string.\n"          //
    "\n"                                                                                   //
    "Returns:\n"                                                                           //
    "  str: 64-digit hex of the 32-byte digest.\n"                                         //
    "Example:\n"                                                                           //
    "  >>> import hashlib\n"                                                               //
    "  >>> sz.SHA256().update(b'abc').hexdigest() == hashlib.sha256(b'abc').hexdigest()\n" //
    "  True";

static char const doc_SHA256_reset[] =                                    //
    "reset(*, capabilities=None) -> SHA256\n"                             //
    "\n"                                                                  //
    "Reset the state to the initial SHA-256 constants and return self.\n" //
    "\n"                                                                  //
    "Returns:\n"                                                          //
    "  SHA256: The same object, emptied and reusable.\n"                  //
    "Example:\n"                                                          //
    "  >>> h = sz.SHA256().update(b'x').reset()\n"                        //
    "  >>> h.hexdigest() == sz.SHA256().hexdigest()\n"                    //
    "  True";

static char const doc_SHA256_copy[] =                                                     //
    "copy() -> SHA256\n"                                                                  //
    "\n"                                                                                  //
    "Return an independent copy of the hasher with identical internal state.\n"           //
    "\n"                                                                                  //
    "Returns:\n"                                                                          //
    "  SHA256: A new object that can be advanced separately from the original.\n"         //
    "Example:\n"                                                                          //
    "  >>> a = sz.SHA256().update(b'ab')\n"                                               //
    "  >>> a.copy().update(b'c').hexdigest() == sz.SHA256().update(b'abc').hexdigest()\n" //
    "  True";

static PyMethodDef SHA256_methods[] = {
    {"update", (PyCFunction)SHA256_update, STRINGZILLA_METHOD_FLAGS, doc_SHA256_update},          //
    {"digest", (PyCFunction)SHA256_digest, STRINGZILLA_METHOD_FLAGS, doc_SHA256_digest},          //
    {"hexdigest", (PyCFunction)SHA256_hexdigest, STRINGZILLA_METHOD_FLAGS, doc_SHA256_hexdigest}, //
    {"reset", (PyCFunction)SHA256_reset, STRINGZILLA_METHOD_FLAGS, doc_SHA256_reset},             //
    {"copy", (PyCFunction)SHA256_copy, METH_NOARGS, doc_SHA256_copy},                             //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *SHA256Type;

static PyObject *SHA256_digest_length(PyObject *self_or_type, void *closure) {
    sz_unused_(self_or_type), sz_unused_(closure);
    return PyLong_FromSize_t(STRINGZILLA_SHA256_DIGEST_LENGTH);
}

/** The digest width, on a hasher and on its class, so callers size an output matrix by it. */
static PyGetSetDef SHA256_getset[] = {
    {"digest_length", SHA256_digest_length, NULL, "Bytes in one SHA-256 digest.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyType_Slot HasherMetaType_slots[] = {
    {Py_tp_base, (void *)&PyType_Type},
    {Py_tp_getset, (void *)SHA256_getset},
    {0, NULL},
};

/** Holds the hashers' class attributes, as an immutable type takes none after creation. */
PyTypeObject *HasherMetaType;
PyType_Spec HasherMetaType_spec = {
    .name = "stringzilla._HasherType",
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = HasherMetaType_slots,
};

static PyType_Slot SHA256Type_slots[] = {
    {Py_tp_doc, (void *)doc_SHA256},
    {Py_tp_new, (void *)SHA256_new},
    {Py_tp_init, (void *)SHA256_init},
    {Py_tp_dealloc, (void *)SHA256_dealloc},
    {Py_tp_methods, (void *)SHA256_methods},
    {Py_tp_getset, (void *)SHA256_getset},
    {0, NULL},
};

PyType_Spec SHA256Type_spec = {
    .name = "stringzilla.SHA256",
    .basicsize = sizeof(SHA256),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = SHA256Type_slots,
};

typedef struct {
    PyObject ob_base;

    /** In the pinned memory @c placement lends, which the host and its device both reach. */
    sz_sha256_state_t *states;

    /** Reused across @c update calls, so streaming never allocates. */
    sz_string_view_t *chunks;

    sz_size_t lanes_count;

    /** The pinned allocator of the capabilities the lanes were placed for, which frees them. */
    sz_allocator_t placement;
} SHA256Multistate;

/** Starts @p lanes_count lanes over, on the host, which alone has single-state kernels. */
static sz_status_t SHA256Multistate_restart_lanes_(sz_sha256_state_t *states, sz_size_t lanes_count) {
    sz_status_t status = sz_success_k;
    for (sz_size_t lane_index = 0; lane_index != lanes_count && status == sz_success_k; ++lane_index)
        status = sz_sha256_state_init_best(&states[lane_index], sz_cap_cpus_k, NULL);
    return status;
}

/** Frees what @c SHA256Multistate_init allocated for @p lanes_count lanes in @p placement. */
static void SHA256Multistate_free_lanes_(sz_sha256_state_t *states, sz_string_view_t *chunks, sz_size_t lanes_count,
                                         sz_allocator_t placement) {
    free(chunks);
    if (!states) return;
    // A null stream, as `Strings` frees its copies, since the lanes' own stream may be gone.
    PyThreadState *const released = sz_py_free_begin_(&placement);
    placement.free(states, lanes_count * sizeof(sz_sha256_state_t), placement.handle, NULL);
    sz_py_free_end_(released);
}

static void SHA256Multistate_dealloc(SHA256Multistate *self) {
    SHA256Multistate_free_lanes_(self->states, self->chunks, self->lanes_count, self->placement);
    sz_py_free_(self);
}

static PyObject *SHA256Multistate_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args), sz_unused_(kwds);
    SHA256Multistate *self = (SHA256Multistate *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    self->states = NULL, self->chunks = NULL, self->lanes_count = 0;
    sz_unused_(sz_allocator_init_heap(&self->placement));
    return (PyObject *)self;
}

static int SHA256Multistate_init(SHA256Multistate *self, PyObject *args, PyObject *kwargs) {
    // Calls hold the lanes without a lock, so rebuilding them under them is refused.
    if (self->states) {
        PyErr_SetString(PyExc_RuntimeError, "SHA256Multistate() is already initialized");
        return -1;
    }
    Py_ssize_t const positional_args_count = PyTuple_Size(args);
    if (positional_args_count != 1) {
        PyErr_SetString(PyExc_TypeError, "SHA256Multistate() takes exactly one positional argument: the lane count");
        return -1;
    }
    PyObject *capabilities_object = NULL, *stream_object = NULL;
    if (kwargs) {
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(kwargs, &pos, &key, &value)) {
            if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) capabilities_object = value;
            else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) stream_object = value;
            else {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", key);
                return -1;
            }
        }
    }
    Py_ssize_t const lanes_count = PyNumber_AsSsize_t(PyTuple_GetItem(args, 0), PyExc_OverflowError);
    if (lanes_count == -1 && PyErr_Occurred()) return -1;
    if (lanes_count < 0) {
        PyErr_SetString(PyExc_ValueError, "The lane count must not be negative");
        return -1;
    }
    sz_capability_t capabilities;
    sz_stream_t stream;
    sz_allocator_t allocator;
    if (sz_py_export_engine_placement(capabilities_object, stream_object, &capabilities, &stream) != 0) return -1;
    sz_status_t status = sz_allocator_init_pinned_best(&allocator, capabilities);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "SHA256Multistate()");
        return -1;
    }

    sz_sha256_state_t *states = NULL;
    sz_string_view_t *chunks = NULL;
    if (lanes_count) {
        states = (sz_sha256_state_t *)allocator.allocate((sz_size_t)lanes_count * sizeof(sz_sha256_state_t),
                                                         allocator.handle, stream);
        chunks = (sz_string_view_t *)malloc((size_t)lanes_count * sizeof(sz_string_view_t));
        if (!states || !chunks) {
            SHA256Multistate_free_lanes_(states, chunks, (sz_size_t)lanes_count, allocator);
            PyErr_NoMemory();
            return -1;
        }
    }
    status = SHA256Multistate_restart_lanes_(states, (sz_size_t)lanes_count);
    if (status != sz_success_k) {
        SHA256Multistate_free_lanes_(states, chunks, (sz_size_t)lanes_count, allocator);
        sz_py_raise_status(status, "SHA256Multistate()");
        return -1;
    }
    self->states = states, self->chunks = chunks, self->lanes_count = (sz_size_t)lanes_count;
    self->placement = allocator;
    return 0;
}

static PyObject *SHA256Multistate_update(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                         PyObject *args_names_tuple) {
    SHA256Multistate *self = (SHA256Multistate *)self_obj;
    if (positional_args_count != 1) {
        PyErr_SetString(PyExc_TypeError, "update() takes exactly one positional argument: the chunks");
        return NULL;
    }
    PyObject *capabilities_object = NULL, *stream_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, i);
        PyObject *const value = args[positional_args_count + i];
        if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "update() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    sz_capability_t capabilities;
    sz_stream_t stream;
    if (sz_py_export_engine_placement(capabilities_object, stream_object, &capabilities, &stream) != 0) return NULL;
    sz_strings_view_t texts;
    PyObject *pin = SHA256_bind_texts_(args[0], &texts, self->chunks, self->lanes_count);
    if (!pin) return NULL;
    if (texts.count != self->lanes_count) {
        Py_DECREF(pin);
        PyErr_Format(PyExc_ValueError, "Expected exactly one chunk per lane, got %zu for %zu lanes", texts.count,
                     self->lanes_count);
        return NULL;
    }

    // Every string is already a raw pointer pinned by `pin`, and the kernel touches no Python object.
    sz_status_t status = sz_success_k;
    if (texts.count) {
        Py_BEGIN_ALLOW_THREADS;
        status = sz_sha256_multistate_update_best(self->states, &texts, capabilities, stream);
        sz_status_t const joined = sz_stream_synchronize_best(capabilities, stream);
        if (status == sz_success_k) status = joined;
        Py_END_ALLOW_THREADS;
    }

    Py_DECREF(pin);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "update()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *SHA256Multistate_digest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                         PyObject *args_names_tuple) {
    SHA256Multistate *self = (SHA256Multistate *)self_obj;
    PyObject *out_obj = NULL;
    if (positional_args_count > 1) {
        PyErr_SetString(PyExc_TypeError, "digest() takes at most one positional argument: the output buffer");
        return NULL;
    }
    if (positional_args_count == 1) out_obj = args[0];

    PyObject *capabilities_object = NULL, *stream_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, i);
        PyObject *const value = args[positional_args_count + i];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "digest() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    sz_capability_t capabilities;
    sz_stream_t stream;
    if (sz_py_export_engine_placement(capabilities_object, stream_object, &capabilities, &stream) != 0) return NULL;

    // Caller buffer path: the C layout is already one contiguous run of digests, so a `(lanes, 32)`
    // row-major matrix of bytes receives them with no copy and no scratch.
    sz_status_t status = sz_success_k;
    if (out_obj && out_obj != Py_None) {
        Py_buffer out_view;
        if (!SHA256_bind_digests_(out_obj, self->lanes_count, &out_view)) return NULL;
        if (self->lanes_count) {
            Py_BEGIN_ALLOW_THREADS;
            status = sz_sha256_multistate_digest_best(self->states, self->lanes_count, (sz_u8_t *)out_view.buf,
                                                      capabilities, stream);
            sz_status_t const joined = sz_stream_synchronize_best(capabilities, stream);
            if (status == sz_success_k) status = joined;
            Py_END_ALLOW_THREADS;
        }
        PyBuffer_Release(&out_view);
        if (status != sz_success_k) {
            sz_py_raise_status(status, "digest()");
            return NULL;
        }
        Py_INCREF(out_obj);
        return out_obj;
    }

    if (!self->lanes_count) return PyList_New(0);
    // A device may write the digests, so they land in the lanes' own memory.
    sz_size_t const digests_bytes = self->lanes_count * STRINGZILLA_SHA256_DIGEST_LENGTH;
    sz_allocator_t const placement = self->placement;
    sz_u8_t *digests = (sz_u8_t *)placement.allocate(digests_bytes, placement.handle, stream);
    if (!digests) return PyErr_NoMemory();
    Py_BEGIN_ALLOW_THREADS;
    status = sz_sha256_multistate_digest_best(self->states, self->lanes_count, digests, capabilities, stream);
    sz_status_t const joined = sz_stream_synchronize_best(capabilities, stream);
    if (status == sz_success_k) status = joined;
    Py_END_ALLOW_THREADS;
    PyObject *result = NULL;
    if (status != sz_success_k) sz_py_raise_status(status, "digest()");
    else result = SHA256_digests_to_list_(digests, self->lanes_count);
    PyThreadState *const released = sz_py_free_begin_(&placement);
    placement.free(digests, digests_bytes, placement.handle, stream);
    sz_py_free_end_(released);
    return result;
}

static PyObject *SHA256Multistate_hexdigest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                            PyObject *args_names_tuple) {
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    int takes_out = 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i)
        takes_out |= PyUnicode_CompareWithASCIIString(PyTuple_GetItem(args_names_tuple, i), "out") == 0;
    if (positional_args_count || takes_out) {
        PyErr_SetString(PyExc_TypeError, "hexdigest() takes only the `capabilities` and `stream` keywords");
        return NULL;
    }
    PyObject *result = SHA256Multistate_digest(self_obj, args, 0, args_names_tuple);
    for (Py_ssize_t lane_index = 0; result && lane_index != PyList_Size(result); ++lane_index) {
        sz_u8_t const *digest = (sz_u8_t const *)PyBytes_AsString(PyList_GetItem(result, lane_index));
        char text[STRINGZILLA_SHA256_DIGEST_LENGTH * 2 + 1];
        for (int byte_index = 0; byte_index < STRINGZILLA_SHA256_DIGEST_LENGTH; ++byte_index)
            snprintf(text + byte_index * 2, 3, "%02x", digest[byte_index]);
        PyObject *hex = PyUnicode_FromString(text);
        if (hex) PyList_SetItem(result, lane_index, hex);
        else Py_CLEAR(result);
    }
    return result;
}

static PyObject *SHA256Multistate_reset(PyObject *self_obj, PyObject *noargs) {
    sz_unused_(noargs);
    SHA256Multistate *self = (SHA256Multistate *)self_obj;
    sz_status_t const status = SHA256Multistate_restart_lanes_(self->states, self->lanes_count);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "reset()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *SHA256Multistate_copy(PyObject *self_obj, PyObject *noargs) {
    sz_unused_(noargs);
    SHA256Multistate *self = (SHA256Multistate *)self_obj;
    SHA256Multistate *copy = (SHA256Multistate *)SHA256Multistate_new(SHA256MultistateType, NULL, NULL);
    if (!copy) return NULL;
    copy->lanes_count = self->lanes_count, copy->placement = self->placement;
    if (self->lanes_count) {
        sz_size_t const states_bytes = self->lanes_count * sizeof(sz_sha256_state_t);
        copy->states = (sz_sha256_state_t *)copy->placement.allocate(states_bytes, copy->placement.handle, NULL);
        copy->chunks = (sz_string_view_t *)malloc((size_t)self->lanes_count * sizeof(sz_string_view_t));
        if (!copy->states || !copy->chunks) {
            Py_DECREF(copy);
            return PyErr_NoMemory();
        }
        memcpy(copy->states, self->states, (size_t)states_bytes);
    }
    return (PyObject *)copy;
}

static Py_ssize_t SHA256Multistate_length(PyObject *self_obj) {
    return (Py_ssize_t)((SHA256Multistate *)self_obj)->lanes_count;
}

static PyObject *SHA256Multistate_lane(PyObject *self_obj, Py_ssize_t lane_index) {
    SHA256Multistate *self = (SHA256Multistate *)self_obj;
    if (lane_index < 0 || (sz_size_t)lane_index >= self->lanes_count) {
        PyErr_SetString(PyExc_IndexError, "Lane index out of range");
        return NULL;
    }
    SHA256 *lane = (SHA256 *)SHA256_new(SHA256Type, NULL, NULL);
    if (!lane) return NULL;
    lane->state = self->states[lane_index];
    return (PyObject *)lane;
}

/** Installs @p lane_obj into a lane, so a finished lane can be retired without disturbing its
 *  neighbours - the pattern that lets a fixed pool of lanes stream a longer list of files. */
static int SHA256Multistate_set_lane(PyObject *self_obj, Py_ssize_t lane_index, PyObject *lane_obj) {
    SHA256Multistate *self = (SHA256Multistate *)self_obj;
    if (lane_index < 0 || (sz_size_t)lane_index >= self->lanes_count) {
        PyErr_SetString(PyExc_IndexError, "Lane index out of range");
        return -1;
    }
    if (!lane_obj) {
        PyErr_SetString(PyExc_TypeError, "Lanes cannot be deleted, only replaced");
        return -1;
    }
    if (!PyObject_TypeCheck(lane_obj, SHA256Type)) {
        PyObject *type_name = sz_py_type_name_(Py_TYPE(lane_obj));
        PyErr_Format(PyExc_TypeError, "Expected a SHA256, got %V", type_name, "?");
        Py_XDECREF(type_name);
        return -1;
    }

    self->states[lane_index] = ((SHA256 const *)lane_obj)->state;
    return 0;
}

static char const doc_SHA256Multistate[] =                                                           //
    "SHA256Multistate(lanes, *, capabilities=None, stream=None)\n"                                   //
    "\n"                                                                                             //
    "Incremental SHA-256 over many independent messages at once, one message per lane.\n"            //
    "\n"                                                                                             //
    "Hashing a single message is a serial dependency chain no instruction set can speed\n"           //
    "up, but independent messages compress in parallel lanes: sixteen at a time on\n"                //
    "AVX-512, eight on AVX2. Feed at least a few kilobytes per lane per call, as shorter\n"          //
    "chunks never reach the lane-parallel path.\n"                                                   //
    "\n"                                                                                             //
    "Lanes are workers rather than messages: assigning `lanes[i] = sz.SHA256()` retires a\n"         //
    "finished lane and starts the next message in it, leaving every other lane streaming.\n"         //
    "\n"                                                                                             //
    "Args:\n"                                                                                        //
    "  lanes (int): How many independent messages to advance together.\n"                            //
    "  capabilities (Capability, optional): A producer's mask, like capabilities_enabled_cuda(0),\n" //
    "    defaulting to capabilities_enabled_cpu; a GPU's lanes live in its pinned memory.\n"         //
    "  stream (Stream, optional): A stream of that vendor, naming the device, or None\n"             //
    "    on the CPU. `update` and `digest` take their own capabilities and stream.\n"                //
    "Example:\n"                                                                                     //
    "  >>> lanes = sz.SHA256Multistate(2)\n"                                                         //
    "  >>> _ = lanes.update([b'Hello, ', b'Goodbye, '])\n"                                           //
    "  >>> _ = lanes.update([b'world!', b'world!'])\n"                                               //
    "  >>> hello, goodbye = lanes.digest()\n"                                                        //
    "  >>> hello == sz.SHA256().update(b'Hello, world!').digest()\n"                                 //
    "  True";

static char const doc_SHA256Multistate_update[] =                                                      //
    "update(chunks, *, capabilities=None, stream=None) -> SHA256Multistate\n"                          //
    "\n"                                                                                               //
    "Append the next chunk of every lane's message.\n"                                                 //
    "\n"                                                                                               //
    "Args:\n"                                                                                          //
    "  chunks (Strings | sequence): Exactly one string-like chunk per lane; may be empty. A Strings\n" //
    "       is read in place, whatever its layout, so a tape never leaves its buffer.\n"               //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled\n"    //
    "       ones; a GPU mask reads chunks from `Strings.to_tape`.\n"                                   //
    "  stream (Stream, optional): A stream of that vendor, joined before returning.\n"                 //
    "Returns:\n"                                                                                       //
    "  SHA256Multistate: The same object, to allow chaining.";

static char const doc_SHA256Multistate_digest[] =                                                 //
    "digest(out=None, *, capabilities=None, stream=None) -> list[bytes] | buffer\n"               //
    "\n"                                                                                          //
    "Return each lane's 32-byte digest, leaving every lane able to accept more data.\n"           //
    "\n"                                                                                          //
    "Args:\n"                                                                                     //
    "  out (buffer, optional): Writable, C-contiguous buffer of bytes holding at least\n"         //
    "       `len(lanes) * 32` of them - a `(len(lanes), 32)` numpy.uint8 matrix receives one\n"   //
    "       digest per row with zero allocation. Defaults to None.\n"                             //
    "  capabilities (Capability, optional): Capabilities to run, as for `update`.\n"              //
    "  stream (Stream, optional): A stream of that vendor, joined before returning.\n"            //
    "Returns:\n"                                                                                  //
    "  list[bytes]: One digest per lane in lane order, or `out` itself when a buffer is given.\n" //
    "Example:\n"                                                                                  //
    "  >>> lanes = sz.SHA256Multistate(2)\n"                                                      //
    "  >>> digests = bytearray(len(lanes) * sz.SHA256.digest_length)\n"                           //
    "  >>> _ = lanes.update([b'abc', b'abc']).digest(out=digests)\n"                              //
    "  >>> bytes(digests[:sz.SHA256.digest_length]) == sz.SHA256().update(b'abc').digest()\n"     //
    "  True";

static char const doc_SHA256Multistate_hexdigest[] =                                     //
    "hexdigest(*, capabilities=None, stream=None) -> list[str]\n"                        //
    "\n"                                                                                 //
    "Return each lane's digest as a 64-character lowercase hex string, in lane order.\n" //
    "\n"                                                                                 //
    "Returns:\n"                                                                         //
    "  list[str]: One 64-digit hex string per lane.";

static char const doc_SHA256Multistate_reset[] =                        //
    "reset() -> SHA256Multistate\n"                                     //
    "\n"                                                                //
    "Return every lane to the initial state, reusing the allocation.\n" //
    "\n"                                                                //
    "Returns:\n"                                                        //
    "  SHA256Multistate: The same object, to allow chaining.";

static char const doc_SHA256Multistate_copy[] =                                //
    "copy() -> SHA256Multistate\n"                                             //
    "\n"                                                                       //
    "Return an independent batch whose lanes hold identical internal state.\n" //
    "\n"                                                                       //
    "Returns:\n"                                                               //
    "  SHA256Multistate: A new object that can be advanced separately from the original.";

static PyMethodDef SHA256Multistate_methods[] = {
    {"update", (PyCFunction)SHA256Multistate_update, STRINGZILLA_METHOD_FLAGS, doc_SHA256Multistate_update},          //
    {"digest", (PyCFunction)SHA256Multistate_digest, STRINGZILLA_METHOD_FLAGS, doc_SHA256Multistate_digest},          //
    {"hexdigest", (PyCFunction)SHA256Multistate_hexdigest, STRINGZILLA_METHOD_FLAGS, doc_SHA256Multistate_hexdigest}, //
    {"reset", (PyCFunction)SHA256Multistate_reset, METH_NOARGS, doc_SHA256Multistate_reset},                          //
    {"copy", (PyCFunction)SHA256Multistate_copy, METH_NOARGS, doc_SHA256Multistate_copy},                             //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *SHA256MultistateType;

static PyType_Slot SHA256MultistateType_slots[] = {
    {Py_tp_doc, (void *)doc_SHA256Multistate},           {Py_tp_new, (void *)SHA256Multistate_new},
    {Py_tp_init, (void *)SHA256Multistate_init},         {Py_tp_dealloc, (void *)SHA256Multistate_dealloc},
    {Py_tp_methods, (void *)SHA256Multistate_methods},   {Py_tp_getset, (void *)SHA256_getset},
    {Py_sq_length, (void *)SHA256Multistate_length},     {Py_sq_item, (void *)SHA256Multistate_lane},
    {Py_sq_ass_item, (void *)SHA256Multistate_set_lane}, {0, NULL},
};

PyType_Spec SHA256MultistateType_spec = {
    .name = "stringzilla.SHA256Multistate",
    .basicsize = sizeof(SHA256Multistate),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = SHA256MultistateType_slots,
};
