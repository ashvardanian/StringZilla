/**
 *  @file python/stringzilla/levenshtein.c
 *  @author Ash Vardanian
 *  @date September 6, 2023
 *  @brief Cross-product Levenshtein edit distances over one prepared batch of queries.
 */
#include "stringzilla.h" // `sz_status_t`, `sz_py_workspace_t`

#include "parallel.h" // `sz_parallel_levenshtein_distances`

/** A batch of queries prepared once and never written again, scored against any number of candidate
 *  collections from any number of threads, each round in its own workspace. */
typedef struct {
    PyObject ob_base;

    /** Owned; freed in @c tp_dealloc; a second @c __init__ is refused. */
    sz_levenshtein_engine_t engine;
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
    Py_BEGIN_ALLOW_THREADS;
    sz_levenshtein_engine_free(&self->engine, STRINGZILLA_NULL);
    Py_END_ALLOW_THREADS;
    sz_py_free_(self);
}

static int LevenshteinEngine_init(LevenshteinEngine *self, PyObject *args, PyObject *kwargs) {
    // Rounds hold the engine without a lock, so rebuilding it under them is refused.
    if (self->engine.tables.host) {
        PyErr_SetString(PyExc_RuntimeError, "LevenshteinEngine() is already initialized");
        return -1;
    }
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

    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = sz_levenshtein_engine_init(&self->engine, &queries, symbol, STRINGZILLA_NULL, capabilities, stream);
    Py_END_ALLOW_THREADS;
    if (status != sz_success_k) {
        sz_py_raise_status(status, "LevenshteinEngine()");
        return -1;
    }
    return 0;
}

#pragma endregion Construction

#pragma region Operations

static char const doc_LevenshteinEngine_distances_workspace[] =                                    //
    "distances_workspace(candidates_count, candidates_bytes=0, *, stream=None) -> Workspace\n"     //
    "\n"                                                                                           //
    "The `workspace=` that `distances` takes for up to that many candidates of that many bytes\n"  //
    "together, from those sizes alone. A device engine ignores the bytes and never joins.\n"       //
    "\n"                                                                                           //
    "Pass the stream the verb will take: every thread of a CPU one writes a scratch of its own.\n" //
    "\n"                                                                                           //
    "Example:\n"                                                                                   //
    "  >>> engine = sz.LevenshteinEngine(sz.Strings(['hello']))\n"                                 //
    "  >>> engine.distances_workspace(2, 9).device.fastest_bytes > 0\n"                            //
    "  True";

static PyObject *LevenshteinEngine_distances_workspace(LevenshteinEngine *self, PyObject *const *args,
                                                       Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "distances_workspace() takes 1 to 2 positional arguments, got %zd",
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
            PyErr_Format(PyExc_TypeError, "distances_workspace() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    sz_size_t candidates_count = 0, candidates_bytes = 0;
    sz_workspace_t needed;
    sz_stream_or_threads_t stream;
    if (!sz_py_export_optional_size(count_object, "candidates_count", 0, &candidates_count)) return NULL;
    if (!sz_py_export_optional_size(bytes_object, "candidates_bytes", 0, &candidates_bytes)) return NULL;
    if (sz_py_export_parallel_stream(stream_object, self->engine.capability, &stream) != 0) return NULL;
    sz_status_t const status = sz_parallel_levenshtein_distances_workspace(&self->engine, candidates_count,
                                                                           candidates_bytes, &needed, stream);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "distances_workspace()");
        return NULL;
    }
    return sz_py_workspace_from_record(&needed);
}

static char const doc_LevenshteinEngine_distances[] =                                                     //
    "distances(candidates, out, *, symbol_counts=None, order=None, bound=None, stream=None,\n"            //
    "          workspace=None) -> None\n"                                                                 //
    "\n"                                                                                                  //
    "Score every prepared query against every candidate, into `out`.\n"                                   //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  candidates (Strings): Texts forming the matrix columns, from `Strings.to_tape` on a GPU.\n"        //
    "  out (buffer): Writable 2-D buffer of pointer-width unsigned integers like numpy.uintp,\n"          //
    "    at least (len(queries), len(candidates)), contiguous along its candidate axis.\n"                //
    "  symbol_counts (buffer, optional): Each candidate's exact length in the engine's symbols,\n"        //
    "    as pointer-width unsigned integers, which a host round reads instead of counting.\n"             //
    "  order (buffer, optional): A permutation of the candidate indices, as pointer-width\n"              //
    "    unsigned integers, to visit them in, grouping similar lengths so a host round runs\n"            //
    "    shorter. A GPU engine reads neither hint.\n"                                                     //
    "  bound (int, optional): The largest distance reported exactly. A candidate past it reports\n"       //
    "    exactly bound + 1, and None keeps every distance exact.\n"                                       //
    "  stream (Stream, optional): A stream of the engine's device, or None for the\n"                     //
    "    calling thread. A device engine enqueues there, so `out` must be device-reachable; a host\n"     //
    "    engine takes only `Stream.cpu`.\n"                                                               //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least the `device.smallest_bytes` of `distances_workspace(len(candidates), candidates_bytes)`\n" //
    "    for the candidates' total bytes. With it the call allocates nothing and, on a GPU,\n"            //
    "    enqueues and returns; without it the call allocates `device.fastest_bytes` itself, and on a\n"   //
    "    GPU waits on the device to free it.\n"                                                           //
    "Example:\n"                                                                                          //
    "  >>> engine = sz.LevenshteinEngine(sz.Strings(['hello', 'world']))\n"                               //
    "  >>> out = memoryview(bytearray(32)).cast('Q', (2, 2))\n"                                           //
    "  >>> workspace = bytearray(engine.distances_workspace(2, 9).device.fastest_bytes)\n"                //
    "  >>> engine.distances(sz.Strings(['hallo', 'word']), out, workspace=workspace)\n"                   //
    "  >>> out[0, 0]\n"                                                                                   //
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
    PyObject *symbol_counts_object = NULL, *order_object = NULL;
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
        else if (PyUnicode_CompareWithASCIIString(key, "symbol_counts") == 0) { symbol_counts_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "order") == 0) { order_object = value; }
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
    if (!self->engine.tables.host) {
        PyErr_SetString(PyExc_ValueError, "LevenshteinEngine holds no prepared queries");
        return NULL;
    }

    sz_capability_t const capability = self->engine.capability;
    sz_strings_view_t candidates;
    sz_stream_or_threads_t stream;
    sz_size_t bound = STRINGZILLA_SIZE_MAX;
    if (!sz_py_export_optional_size(bound_object, "bound", STRINGZILLA_SIZE_MAX, &bound)) return NULL;
    if (sz_py_export_parallel_stream(stream_object, self->engine.capability, &stream) != 0) return NULL;
    if (sz_py_export_strings(candidates_obj, "candidates", &candidates) != 0) return NULL;

    sz_size_t const extents[2] = {self->engine.count, candidates.count};
    sz_size_t strides[2];
    Py_buffer out_view;
    if (sz_py_export_output_buffer(out_obj, "out", (Py_ssize_t)sizeof(sz_size_t), 2, extents, &out_view, strides) != 0)
        return NULL;
    if (strides[1] != sizeof(sz_size_t)) {
        PyErr_SetString(PyExc_ValueError, "out must be contiguous along its candidate axis");
        PyBuffer_Release(&out_view);
        return NULL;
    }
    Py_buffer hint_views[2] = {{0}, {0}};
    PyObject *const hint_objects[2] = {symbol_counts_object, order_object};
    char const *const hint_names[2] = {"symbol_counts", "order"};
    for (int hint = 0; hint != 2; ++hint) {
        if (!hint_objects[hint] || hint_objects[hint] == Py_None) continue;
        if (sz_py_export_contiguous_buffer(hint_objects[hint], hint_names[hint], PyBUF_CONTIG_RO,
                                           (Py_ssize_t)sizeof(sz_size_t), candidates.count, &hint_views[hint]) != 0) {
            if (hint) PyBuffer_Release(&hint_views[0]);
            PyBuffer_Release(&out_view);
            return NULL;
        }
    }
    sz_size_t const *const symbol_counts = (sz_size_t const *)hint_views[0].buf,
                           *const order = (sz_size_t const *)hint_views[1].buf;
    for (sz_size_t rank = 0; order && rank != candidates.count; ++rank)
        if (order[rank] >= candidates.count) {
            PyErr_Format(PyExc_ValueError, "order holds index %zu past the %zu candidates", (size_t)order[rank],
                         (size_t)candidates.count);
            PyBuffer_Release(&hint_views[0]), PyBuffer_Release(&hint_views[1]), PyBuffer_Release(&out_view);
            return NULL;
        }
    // A host round decodes rune candidates into its workspace, so their bytes size it.
    sz_size_t const candidates_bytes = capability <= sz_cap_cpus_k ? sz_py_strings_bytes(&candidates) : 0;
    sz_workspace_t needed = {0};
    sz_status_t status = sz_parallel_levenshtein_distances_workspace(&self->engine, candidates.count, candidates_bytes,
                                                                     &needed, stream);
    if (status != sz_success_k) {
        PyBuffer_Release(&hint_views[0]), PyBuffer_Release(&hint_views[1]), PyBuffer_Release(&out_view);
        sz_py_raise_status(status, "distances()");
        return NULL;
    }
    sz_py_workspace_t scratch;
    if (!sz_py_workspace_open(&scratch, workspace_object, sz_py_workspace_span(needed.device.smallest_bytes),
                              capability)) {
        PyBuffer_Release(&hint_views[0]), PyBuffer_Release(&hint_views[1]), PyBuffer_Release(&out_view);
        return NULL;
    }

    sz_size_t *const distances = (sz_size_t *)out_view.buf;
    Py_BEGIN_ALLOW_THREADS;
    if (status == sz_success_k)
        status = sz_py_workspace_begin(&scratch, needed.device.fastest_bytes, capability, stream.handle);
    if (status == sz_success_k)
        status = sz_parallel_levenshtein_distances(&self->engine, &candidates, symbol_counts, order, bound, distances,
                                                   strides[0], scratch.data, scratch.bytes, stream);
    sz_py_workspace_end(&scratch, stream.handle);
    Py_END_ALLOW_THREADS;
    sz_py_workspace_close(&scratch);
    PyBuffer_Release(&hint_views[0]), PyBuffer_Release(&hint_views[1]), PyBuffer_Release(&out_view);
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
    "    defaulting to capabilities_enabled_cpu.\n"                                                  //
    "  stream (Stream, optional): A stream of that vendor, naming the device, or None\n"             //
    "    on the CPU.\n"                                                                              //
    "Example:\n"                                                                                     //
    "  >>> engine = sz.LevenshteinEngine(sz.Strings(['hello']), symbol='bytes')\n"                   //
    "  >>> out = memoryview(bytearray(8)).cast('Q', (1, 1))\n"                                       //
    "  >>> engine.distances(sz.Strings(['hallo']), out)\n"                                           //
    "  >>> out[0, 0]\n"                                                                              //
    "  1";

static PyMethodDef LevenshteinEngine_methods[] = {
    {"distances", (PyCFunction)LevenshteinEngine_distances, STRINGZILLA_METHOD_FLAGS, doc_LevenshteinEngine_distances},
    {"distances_workspace", (PyCFunction)LevenshteinEngine_distances_workspace, STRINGZILLA_METHOD_FLAGS,
     doc_LevenshteinEngine_distances_workspace},
    {NULL, NULL, 0, NULL},
};

static PyMemberDef LevenshteinEngine_members[] = {
    {"count", Py_T_PYSSIZET, offsetof(LevenshteinEngine, engine.count), Py_READONLY,
     "Queries prepared, the first axis of every output."},
    {"nbytes", Py_T_PYSSIZET, offsetof(LevenshteinEngine, engine.tables.bytes), Py_READONLY,
     "Bytes of the prepared block."},
    {NULL, 0, 0, 0, NULL},
};

static PyGetSetDef LevenshteinEngine_getset[] = {
    {"capabilities", sz_py_engine_capabilities, NULL, "The Capability every round runs with.",
     (void *)offsetof(LevenshteinEngine, engine.capability)},
    {NULL, NULL, NULL, NULL, NULL},
};

PyTypeObject *LevenshteinEngineType;

static PyType_Slot LevenshteinEngineType_slots[] = {
    {Py_tp_doc, (void *)doc_LevenshteinEngine},         {Py_tp_new, (void *)PyType_GenericNew},
    {Py_tp_init, (void *)LevenshteinEngine_init},       {Py_tp_dealloc, (void *)LevenshteinEngine_dealloc},
    {Py_tp_methods, (void *)LevenshteinEngine_methods}, {Py_tp_members, (void *)LevenshteinEngine_members},
    {Py_tp_getset, (void *)LevenshteinEngine_getset},   {0, NULL},
};

PyType_Spec LevenshteinEngineType_spec = {
    .name = "stringzilla.LevenshteinEngine",
    .basicsize = sizeof(LevenshteinEngine),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = LevenshteinEngineType_slots,
};

#pragma endregion Type Registration
