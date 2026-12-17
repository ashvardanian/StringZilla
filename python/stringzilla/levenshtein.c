/**
 *  @file python/stringzilla/levenshtein.c
 *  @author Ash Vardanian
 *  @date September 6, 2023
 *  @brief Cross-product Levenshtein edit distances over one prepared batch of queries.
 */
#include "stringzilla.h"

/** A batch of queries prepared once, scored against a fresh collection of candidates each round. */
typedef struct {
    PyObject ob_base;

    /** Owned; freed in @c tp_dealloc, rebuilt by a second @c __init__. */
    sz_levenshtein_engine_t engine;

    /** Rounds scoring the engine now, each on its own workspace, which a rebuild must wait out. */
    sz_size_t rounds;

    /** Guards @c engine against a rebuild and @c rounds. */
    sz_py_mutex_t mutex;
} LevenshteinEngine;

#pragma region Construction

/** Reads the alphabet name a batch counts its distances in, defaulting to bytes. */
static int parse_levenshtein_symbol_(PyObject *symbol_obj, sz_levenshtein_symbol_t *result) {
    if (!symbol_obj || symbol_obj == Py_None) {
        *result = sz_levenshtein_bytes_k;
        return 0;
    }
    if (!PyUnicode_Check(symbol_obj)) {
        PyErr_SetString(PyExc_TypeError, "symbol must be a string");
        return -1;
    }
    if (PyUnicode_CompareWithASCIIString(symbol_obj, "bytes") == 0) {
        *result = sz_levenshtein_bytes_k;
        return 0;
    }
    if (PyUnicode_CompareWithASCIIString(symbol_obj, "runes") == 0) {
        *result = sz_levenshtein_runes_k;
        return 0;
    }
    PyErr_SetString(PyExc_ValueError, "Unknown symbol, expected 'bytes' or 'runes'");
    return -1;
}

static void LevenshteinEngine_dealloc(LevenshteinEngine *self) {
    sz_levenshtein_engine_free(&self->engine, STRINGZILLA_NULL);
    sz_py_mutex_close_(&self->mutex);
    sz_py_free_(self);
}

static int LevenshteinEngine_init(LevenshteinEngine *self, PyObject *args, PyObject *kwargs) {
    Py_ssize_t const positional_count = args ? PyTuple_Size(args) : 0;
    if (positional_count < 1 || positional_count > 2) {
        PyErr_Format(PyExc_TypeError, "LevenshteinEngine() takes 1 to 2 positional arguments, got %zd",
                     positional_count);
        return -1;
    }
    PyObject *const queries_obj = PyTuple_GetItem(args, 0);
    PyObject *symbol_obj = positional_count > 1 ? PyTuple_GetItem(args, 1) : NULL;
    PyObject *capabilities_object = NULL, *stream_object = NULL;
    if (kwargs) {
        Py_ssize_t keyword_cursor = 0;
        PyObject *key = NULL, *value = NULL;
        while (PyDict_Next(kwargs, &keyword_cursor, &key, &value)) {
            if (PyUnicode_CompareWithASCIIString(key, "symbol") == 0) {
                if (symbol_obj) {
                    PyErr_SetString(PyExc_TypeError, "LevenshteinEngine() got multiple values for argument 'symbol'");
                    return -1;
                }
                symbol_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
            else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
            else {
                PyErr_Format(PyExc_TypeError, "LevenshteinEngine() got an unexpected keyword argument '%U'", key);
                return -1;
            }
        }
    }

    sz_strings_view_t queries;
    sz_levenshtein_symbol_t symbol;
    sz_capability_t capabilities;
    sz_stream_t stream;
    if (sz_py_export_strings(queries_obj, "queries", &queries) != 0) return -1;
    if (parse_levenshtein_symbol_(symbol_obj, &symbol) != 0) return -1;
    if (sz_py_export_engine_placement(capabilities_object, stream_object, &capabilities, &stream) != 0) return -1;
    if (sz_py_mutex_open_(&self->mutex) != 0) return -1;

    sz_status_t status = sz_success_k;
    sz_size_t busy;
    Py_BEGIN_ALLOW_THREADS;
    sz_py_mutex_lock_(&self->mutex);
    busy = self->rounds;
    if (!busy) {
        sz_levenshtein_engine_free(&self->engine, STRINGZILLA_NULL);
        status = sz_levenshtein_engine_init(&self->engine, &queries, symbol, capabilities, STRINGZILLA_NULL, stream);
    }
    sz_py_mutex_unlock_(&self->mutex);
    Py_END_ALLOW_THREADS;
    if (busy) {
        PyErr_SetString(PyExc_RuntimeError, "LevenshteinEngine() cannot rebuild while another thread scores it");
        return -1;
    }
    if (status != sz_success_k) {
        sz_py_raise_status(status, "LevenshteinEngine()");
        return -1;
    }
    return 0;
}

#pragma endregion Construction

#pragma region Operations

static char const doc_LevenshteinEngine_workspace_bytes[] =                                          //
    "workspace_bytes(candidates_count, candidates_bytes=0, *, stream=None) -> int\n"                 //
    "\n"                                                                                             //
    "Bytes of the `workspace=` that `distances` takes for up to that many candidates of that many\n" //
    "bytes together, from those sizes alone. A device engine ignores the bytes and never joins.\n"   //
    "\n"                                                                                             //
    "Example:\n"                                                                                     //
    "  >>> engine = sz.LevenshteinEngine(sz.Strings(['hello']))\n"                                   //
    "  >>> engine.workspace_bytes(2, 9) > 0\n"                                                       //
    "  True";

static PyObject *LevenshteinEngine_workspace_bytes(LevenshteinEngine *self, PyObject *const *args,
                                                   Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "workspace_bytes() takes 1 to 2 positional arguments, got %zd",
                     positional_args_count);
        return NULL;
    }
    PyObject *const count_object = args[0];
    PyObject *bytes_object = positional_args_count > 1 ? args[1] : NULL;
    PyObject *stream_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "candidates_bytes") == 0) { bytes_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "workspace_bytes() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    sz_size_t candidates_count = 0, candidates_bytes = 0, workspace_bytes = 0;
    sz_stream_t stream = NULL;
    if (!sz_py_export_optional_size(count_object, "candidates_count", 0, &candidates_count)) return NULL;
    if (!sz_py_export_optional_size(bytes_object, "candidates_bytes", 0, &candidates_bytes)) return NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    sz_status_t status;
    sz_py_mutex_lock_(&self->mutex);
    status = sz_levenshtein_distances_workspace(&self->engine, candidates_count, candidates_bytes, &workspace_bytes,
                                                stream);
    sz_py_mutex_unlock_(&self->mutex);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "workspace_bytes()");
        return NULL;
    }
    return PyLong_FromSize_t(workspace_bytes);
}

static char const doc_LevenshteinEngine_distances[] =                                               //
    "distances(candidates, out, *, bound=None, stream=None, workspace=None) -> None\n"              //
    "\n"                                                                                            //
    "Score every prepared query against every candidate, into `out`.\n"                             //
    "\n"                                                                                            //
    "Args:\n"                                                                                       //
    "  candidates (Strings): Texts forming the matrix columns, from `Strings.copy` on a GPU.\n"     //
    "  out (buffer): Writable 2-D buffer of pointer-width unsigned integers like numpy.uintp,\n"    //
    "    at least (len(queries), len(candidates)), contiguous along its candidate axis.\n"          //
    "  bound (int, optional): The largest distance reported exactly. A candidate past it reports\n" //
    "    exactly bound + 1, and None keeps every distance exact.\n"                                 //
    "  stream (int, optional): A stream of the engine's device as an integer, or None for the\n"    //
    "    default. A device engine enqueues there, so `out` must be device-reachable; a host\n"      //
    "    engine raises BufferError.\n"                                                              //
    "  workspace (buffer, optional): Writable contiguous scratch of at least `workspace_bytes`\n"   //
    "    for these candidates, device-reachable on a device, untouched until the call is done.\n"   //
    "    With it a device call enqueues and returns without allocating; without it every call\n"    //
    "    allocates its own, and a device call returns only once the device is done with it.\n"      //
    "Example:\n"                                                                                    //
    "  >>> engine = sz.LevenshteinEngine(sz.Strings(['hello', 'world']))\n"                         //
    "  >>> out = memoryview(bytearray(32)).cast('Q', (2, 2))\n"                                     //
    "  >>> workspace = bytearray(engine.workspace_bytes(2, 9))\n"                                   //
    "  >>> engine.distances(sz.Strings(['hallo', 'word']), out, workspace=workspace)\n"             //
    "  >>> out[0, 0]\n"                                                                             //
    "  1";

static PyObject *LevenshteinEngine_distances(LevenshteinEngine *self, PyObject *const *args,
                                             Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "distances() takes 1 to 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const candidates_obj = args[0];
    PyObject *out_obj = positional_args_count > 1 ? args[1] : NULL;
    PyObject *bound_object = NULL, *stream_object = NULL, *workspace_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (out_obj) {
                PyErr_SetString(PyExc_TypeError, "distances() got multiple values for argument 'out'");
                return NULL;
            }
            out_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "bound") == 0) { bound_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "distances() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!out_obj) {
        PyErr_SetString(PyExc_TypeError, "distances() needs an `out` buffer to write into");
        return NULL;
    }
    if (!self->engine.memory) {
        PyErr_SetString(PyExc_ValueError, "LevenshteinEngine holds no prepared queries");
        return NULL;
    }

    sz_capability_t const capability = self->engine.capability;
    sz_strings_view_t candidates;
    sz_stream_t stream = NULL;
    sz_size_t bound = STRINGZILLA_SIZE_MAX;
    if (!sz_py_export_optional_size(bound_object, "bound", STRINGZILLA_SIZE_MAX, &bound)) return NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    if (sz_py_export_strings(candidates_obj, "candidates", &candidates) != 0) return NULL;

    sz_size_t const extents[2] = {self->engine.count, candidates.count};
    sz_size_t strides[2];
    Py_buffer out_view, workspace_view = {0};
    if (sz_py_export_output_buffer(out_obj, "out", (Py_ssize_t)sizeof(sz_size_t), 2, extents, &out_view, strides) != 0)
        return NULL;
    if (strides[1] != sizeof(sz_size_t)) {
        PyErr_SetString(PyExc_ValueError, "out must be contiguous along its candidate axis");
        PyBuffer_Release(&out_view);
        return NULL;
    }
    if (workspace_object && workspace_object != Py_None &&
        PyObject_GetBuffer(workspace_object, &workspace_view, PyBUF_CONTIG) != 0) {
        PyBuffer_Release(&out_view);
        return NULL;
    }

    sz_size_t *const distances = (sz_size_t *)out_view.buf;
    sz_status_t status = sz_success_k;
    sz_levenshtein_engine_t engine;
    sz_allocator_t allocator;
    void *workspace = workspace_view.buf, *allocated = STRINGZILLA_NULL;
    sz_size_t workspace_bytes = (sz_size_t)workspace_view.len, candidates_bytes = 0;
    sz_bool_t counted;
    Py_BEGIN_ALLOW_THREADS;
    sz_py_mutex_lock_(&self->mutex);
    // Another thread may have rebuilt the engine for another vendor or shape meanwhile.
    if (stream && sz_py_vendor_(self->engine.capability) != sz_py_vendor_(capability))
        status = sz_device_code_mismatch_k;
    else if (self->engine.count != extents[0]) status = sz_unexpected_dimensions_k;
    engine = self->engine;
    counted = status == sz_success_k ? sz_true_k : sz_false_k;
    self->rounds += counted;
    sz_py_mutex_unlock_(&self->mutex);
    // A host round decodes rune candidates into its workspace, so their bytes size it.
    if (status == sz_success_k && !workspace && engine.capability <= sz_cap_cpus_k) {
        sz_string_view_t views[64];
        for (sz_size_t index = 0; index != candidates.count; ++index) {
            if (index % 64 == 0) sz_strings_get_block_(&candidates, index, views);
            candidates_bytes += views[index % 64].length;
        }
    }
    if (status == sz_success_k && !workspace)
        status = sz_levenshtein_distances_workspace(&engine, candidates.count, candidates_bytes, &workspace_bytes,
                                                    stream);
    if (status == sz_success_k && !workspace && workspace_bytes)
        status = sz_allocator_init_unified_best(&allocator, engine.capability);
    if (status == sz_success_k && !workspace && workspace_bytes) {
        workspace = allocated = allocator.allocate(workspace_bytes, allocator.handle, stream);
        if (!allocated) status = sz_bad_alloc_k;
    }
    if (status == sz_success_k)
        status = sz_levenshtein_distances(&engine, &candidates, STRINGZILLA_NULL, STRINGZILLA_NULL, bound, distances,
                                          strides[0], workspace, workspace_bytes, stream);
    // A device frees the workspace it allocated once it is done with what the call queued.
    if (allocated) allocator.free(allocated, workspace_bytes, allocator.handle, stream);
    if (counted) {
        sz_py_mutex_lock_(&self->mutex);
        --self->rounds;
        sz_py_mutex_unlock_(&self->mutex);
    }
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&out_view);
    if (workspace_view.obj) PyBuffer_Release(&workspace_view);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "distances()");
        return NULL;
    }
    Py_RETURN_NONE;
}

#pragma endregion Operations

#pragma region Type Registration

static char const doc_LevenshteinEngine[] =                                                          //
    "LevenshteinEngine(queries, symbol='bytes', *, capabilities=None, stream=None)\n"                //
    "\n"                                                                                             //
    "Prepare a batch of queries once and score it against many collections of candidates.\n"         //
    "\n"                                                                                             //
    "Unit-cost Myers bit-parallel edit distance: every query is packed into match masks at\n"        //
    "construction, and each round streams the candidates past them.\n"                               //
    "\n"                                                                                             //
    "Args:\n"                                                                                        //
    "  queries (Strings): Patterns every candidate is scored against.\n"                             //
    "  symbol (str, optional): 'bytes' counts byte edits, 'runes' counts UTF-8 rune edits.\n"        //
    "  capabilities (Capability, optional): A producer's mask, like capabilities_enabled_cuda(0),\n" //
    "    defaulting to capabilities_enabled_cpu().\n"                                                //
    "  stream (int, optional): A stream of that vendor as an integer, naming the device, or None\n"  //
    "    for the default.\n"                                                                         //
    "Example:\n"                                                                                     //
    "  >>> engine = sz.LevenshteinEngine(sz.Strings(['hello']), symbol='bytes')\n"                   //
    "  >>> out = memoryview(bytearray(8)).cast('Q', (1, 1))\n"                                       //
    "  >>> engine.distances(sz.Strings(['hallo']), out)\n"                                           //
    "  >>> out[0, 0]\n"                                                                              //
    "  1";

static PyMethodDef LevenshteinEngine_methods[] = {
    {"distances", (PyCFunction)LevenshteinEngine_distances, STRINGZILLA_METHOD_FLAGS, doc_LevenshteinEngine_distances},
    {"workspace_bytes", (PyCFunction)LevenshteinEngine_workspace_bytes, STRINGZILLA_METHOD_FLAGS,
     doc_LevenshteinEngine_workspace_bytes},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *LevenshteinEngineType;

static PyType_Slot LevenshteinEngineType_slots[] = {
    {Py_tp_doc, (void *)doc_LevenshteinEngine},         {Py_tp_new, (void *)PyType_GenericNew},
    {Py_tp_init, (void *)LevenshteinEngine_init},       {Py_tp_dealloc, (void *)LevenshteinEngine_dealloc},
    {Py_tp_methods, (void *)LevenshteinEngine_methods}, {0, NULL},
};

PyType_Spec LevenshteinEngineType_spec = {
    .name = "stringzilla.LevenshteinEngine",
    .basicsize = sizeof(LevenshteinEngine),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = LevenshteinEngineType_slots,
};

#pragma endregion Type Registration
