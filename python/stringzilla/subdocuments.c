/**
 *  @file python/stringzilla/subdocuments.c
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief JSONPath and XPath extraction over one compiled vocabulary of paths.
 */
#include "stringzilla.h" // `sz_status_t`, `sz_py_workspace_t`

#include "parallel.h" // `sz_parallel_subdocuments_search`

/** A vocabulary of paths compiled once and never written again, pulling what they select out of
 *  any number of document collections from any number of threads, each call in its own workspace,
 *  so no lock guards it. */
typedef struct {
    PyObject ob_base;

    /** Owned; freed in @c tp_dealloc; a second @c __init__ is refused. */
    sz_subdocuments_engine_t engine;
} SubdocumentsEngine;

/** Raises for @p status, naming the path or document at @p malformed_index
 *  when it broke its grammar. */
static void SubdocumentsEngine_raise_(sz_status_t status, char const *context, char const *subject,
                                      sz_size_t malformed_index) {
    if (status == sz_invalid_syntax_k)
        PyErr_Format(PyExc_ValueError, "%s: %s %zu breaks its grammar or leaves the supported subset", context, subject,
                     (size_t)malformed_index);
    else sz_py_raise_status(status, context);
}

#pragma region Construction

/** Reads the grammar of every document, which also picks the path language. */
static int parse_format_(PyObject *format_object, sz_subdocuments_format_t *result) {
    if (!format_object || format_object == Py_None) {
        *result = sz_subdocuments_json_k;
        return 0;
    }
    if (!PyUnicode_Check(format_object)) {
        PyErr_SetString(PyExc_TypeError, "format must be a string");
        return -1;
    }
    if (PyUnicode_CompareWithASCIIString(format_object, "json") == 0) {
        *result = sz_subdocuments_json_k;
        return 0;
    }
    if (PyUnicode_CompareWithASCIIString(format_object, "xml") == 0) {
        *result = sz_subdocuments_xml_k;
        return 0;
    }
    PyErr_SetString(PyExc_ValueError, "Unknown format, expected 'json' or 'xml'");
    return -1;
}

static void SubdocumentsEngine_dealloc(SubdocumentsEngine *self) {
    Py_BEGIN_ALLOW_THREADS;
    sz_subdocuments_engine_free(&self->engine, STRINGZILLA_NULL);
    Py_END_ALLOW_THREADS;
    sz_py_free_(self);
}

static int SubdocumentsEngine_init(SubdocumentsEngine *self, PyObject *args, PyObject *kwargs) {
    // Calls hold the engine without a lock, so rebuilding it under them is refused.
    if (self->engine.tables.host) {
        PyErr_SetString(PyExc_RuntimeError, "SubdocumentsEngine() is already initialized");
        return -1;
    }
    Py_ssize_t const positional_count = args ? PyTuple_Size(args) : 0;
    if (positional_count < 1 || positional_count > 2) {
        PyErr_Format(PyExc_TypeError, "SubdocumentsEngine() takes 1 to 2 positional arguments, got %zd",
                     positional_count);
        return -1;
    }
    PyObject *const paths_object = PyTuple_GetItem(args, 0);
    PyObject *format_object = positional_count > 1 ? PyTuple_GetItem(args, 1) : NULL;
    PyObject *capabilities_object = NULL, *stream_object = NULL;
    if (kwargs) {
        Py_ssize_t keyword_cursor = 0;
        PyObject *key = NULL, *value = NULL;
        while (PyDict_Next(kwargs, &keyword_cursor, &key, &value)) {
            if (PyUnicode_CompareWithASCIIString(key, "format") == 0) {
                if (format_object) {
                    PyErr_SetString(PyExc_TypeError, "SubdocumentsEngine() got multiple values for argument 'format'");
                    return -1;
                }
                format_object = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
            else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
            else {
                PyErr_Format(PyExc_TypeError, "SubdocumentsEngine() got an unexpected keyword argument '%U'", key);
                return -1;
            }
        }
    }

    sz_strings_view_t paths;
    sz_subdocuments_format_t format;
    sz_capability_t capabilities;
    sz_stream_t stream;
    sz_size_t malformed_index = 0;
    if (sz_py_export_strings(paths_object, "paths", &paths) != 0) return -1;
    if (parse_format_(format_object, &format) != 0) return -1;
    if (sz_py_export_engine_placement(capabilities_object, stream_object, &capabilities, &stream) != 0) return -1;

    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = sz_subdocuments_engine_init(&self->engine, &paths, format, sz_subdocuments_options_none_k,
                                         &malformed_index, STRINGZILLA_NULL, capabilities, stream);
    Py_END_ALLOW_THREADS;
    if (status != sz_success_k) {
        SubdocumentsEngine_raise_(status, "SubdocumentsEngine()", "path", malformed_index);
        return -1;
    }
    return 0;
}

#pragma endregion Construction

#pragma region Operations

/** Refuses a verb called on an object whose vocabulary was never compiled. */
static int SubdocumentsEngine_ready_(SubdocumentsEngine *self) {
    if (self->engine.tables.host) return 0;
    PyErr_SetString(PyExc_ValueError, "SubdocumentsEngine holds no compiled vocabulary");
    return -1;
}

/** One call's workspace and its two verdict words: the caller's, or, on a CPU, ones the binding
 *  takes and reads itself. */
typedef struct {
    sz_py_workspace_t scratch;

    /** The workspace the call takes, before the helper aligns it. */
    sz_workspace_t needed;

    Py_buffer malformed_view, overflow_view;

    /** Where the call writes its verdicts: the caller's words, or @c read. */
    sz_size_t *malformed, *overflow;

    /** The verdicts a CPU call writes when the caller passed no words. */
    sz_size_t read[2];
} SubdocumentsRound;

/** Binds a verb's optional @p workspace_object, @p malformed_object and @p overflow_object for
 *  @p documents, refusing a short workspace, and a device call without all three, as sizing a
 *  workspace would read the documents on the host and a device call reports by its words alone.
 *  Holds the GIL. */
static int SubdocumentsRound_open_(SubdocumentsRound *round, SubdocumentsEngine *self, PyObject *workspace_object,
                                   PyObject *malformed_object, PyObject *overflow_object,
                                   sz_strings_view_t const *documents, sz_stream_or_threads_t stream) {
    sz_capability_t const capability = self->engine.capability;
    sz_bool_t const has_workspace = (sz_bool_t)(workspace_object && workspace_object != Py_None);
    sz_bool_t const has_malformed = (sz_bool_t)(malformed_object && malformed_object != Py_None);
    sz_bool_t const has_overflow = (sz_bool_t)(overflow_object && overflow_object != Py_None);
    sz_status_t status;
    memset(round, 0, sizeof(*round));
    round->malformed = &round->read[0], round->overflow = &round->read[1];
    if (has_malformed != has_overflow || (capability > sz_cap_cpus_k && (!has_workspace || !has_malformed))) {
        PyErr_SetString(PyExc_TypeError,
                        "a device call needs a `workspace=` of `workspace(count, bytes)`, and any call given " //
                        "a `malformed=` word needs an `overflow=` word too");
        return -1;
    }
    // Only a workspace the binding allocates reads the documents' lengths; C refuses a short one.
    status = sz_parallel_subdocuments_workspace(
        &self->engine, documents->count, has_workspace ? 0 : sz_py_strings_longest(documents), &round->needed, stream);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "workspace");
        return -1;
    }
    if (!sz_py_workspace_open(&round->scratch, workspace_object,
                              sz_py_workspace_span(round->needed.device.smallest_bytes), capability))
        return -1;
    if (!has_malformed) return 0;
    if (sz_py_export_contiguous_buffer(malformed_object, "malformed", PyBUF_CONTIG, (Py_ssize_t)sizeof(sz_size_t), 1,
                                       &round->malformed_view) == 0) {
        if (sz_py_export_contiguous_buffer(overflow_object, "overflow", PyBUF_CONTIG, (Py_ssize_t)sizeof(sz_size_t), 1,
                                           &round->overflow_view) == 0) {
            round->malformed = (sz_size_t *)round->malformed_view.buf;
            round->overflow = (sz_size_t *)round->overflow_view.buf;
            return 0;
        }
        PyBuffer_Release(&round->malformed_view);
    }
    sz_py_workspace_close(&round->scratch);
    return -1;
}

/** Takes the call's workspace from the helper. Called without the GIL. */
static sz_status_t SubdocumentsRound_begin_(SubdocumentsRound *round, sz_capability_t capability,
                                            sz_stream_or_threads_t stream) {
    return sz_py_workspace_begin(&round->scratch, round->needed.device.fastest_bytes, capability, stream.handle);
}

/** Releases the call's buffers and raises for a failed @p status, naming a malformed document, or
 *  for an overflow the binding read itself, which leaves the outputs undefined. Holds the GIL. */
static int SubdocumentsRound_close_(SubdocumentsRound *round, sz_status_t status, char const *context) {
    // Only a finished CPU walk returns this status, so the words a device stream fills stay unread.
    sz_size_t const malformed_index = status == sz_invalid_syntax_k ? *round->malformed : 0;
    sz_py_workspace_close(&round->scratch);
    PyBuffer_Release(&round->malformed_view), PyBuffer_Release(&round->overflow_view);
    if (status != sz_success_k) {
        SubdocumentsEngine_raise_(status, context, "document", malformed_index);
        return -1;
    }
    if (!round->read[1]) return 0;
    PyErr_Format(PyExc_RuntimeError, "%s left %zu documents past its workspace, so its outputs are undefined", context,
                 (size_t)round->read[1]);
    return -1;
}

static char const doc_SubdocumentsEngine_workspace[] =                                             //
    "workspace(documents_count, documents_bytes=0, *, stream=None) -> Workspace\n"                 //
    "\n"                                                                                           //
    "The `workspace=` that every verb takes for up to that many documents of that many\n"          //
    "bytes together, from those sizes alone. One size serves every verb, and no call joins.\n"     //
    "\n"                                                                                           //
    "Pass the stream the verb will take: every thread of a CPU one writes a scratch of its own.\n" //
    "\n"                                                                                           //
    "Example:\n"                                                                                   //
    "  >>> engine = sz.SubdocumentsEngine(sz.Strings(['$..name']))\n"                              //
    "  >>> engine.workspace(2, 64).device.fastest_bytes > 0\n"                                     //
    "  True";

static PyObject *SubdocumentsEngine_workspace(SubdocumentsEngine *self, PyObject *const *args,
                                              Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "workspace() takes 1 to 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const count_object = args[0];
    PyObject *bytes_object = positional_args_count > 1 ? args[1] : NULL, *stream_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "documents_bytes") == 0) { bytes_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "workspace() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (SubdocumentsEngine_ready_(self) != 0) return NULL;
    sz_size_t documents_count = 0, documents_bytes = 0;
    sz_workspace_t needed;
    sz_stream_or_threads_t stream;
    if (!sz_py_export_optional_size(count_object, "documents_count", 0, &documents_count)) return NULL;
    if (!sz_py_export_optional_size(bytes_object, "documents_bytes", 0, &documents_bytes)) return NULL;
    if (sz_py_export_parallel_stream(stream_object, self->engine.capability, &stream) != 0) return NULL;
    sz_status_t const status = sz_parallel_subdocuments_workspace(&self->engine, documents_count, documents_bytes,
                                                                  &needed, stream);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "workspace()");
        return NULL;
    }
    return sz_py_workspace_from_record(&needed);
}

static char const doc_SubdocumentsEngine_contains[] =                                                   //
    "contains(documents, out, *, stream=None, workspace=None, malformed=None, overflow=None) -> None\n" //
    "\n"                                                                                                //
    "Mark which documents hold a node some path selects, one bit per document, eight to a byte,\n"      //
    "the lowest first.\n"                                                                               //
    "\n"                                                                                                //
    "Args:\n"                                                                                           //
    "  documents (Strings): Documents to walk, from `Strings.to_tape` on a GPU.\n"                      //
    "  out (buffer): Writable 1-D buffer of (len(documents) + 7) // 8 bytes.\n"                         //
    "  stream (Stream, optional): A stream of the engine's device, or None for the calling thread.\n"   //
    "  workspace (buffer, optional): At least `workspace(...).device.smallest_bytes` for these\n"       //
    "    documents, which the call writes; a CPU call without one takes its own, a device call\n"       //
    "    without one refuses.\n"                                                                        //
    "  malformed (buffer, optional): One pointer-width word, written with the first malformed\n"        //
    "    document or len(documents) when none is; a device call needs it and only reports there.\n"     //
    "  overflow (buffer, optional): One pointer-width word, zero when the call ran whole; given\n"      //
    "    with `malformed`, and without them the binding raises for an overflow itself.\n"               //
    "Raises:\n"                                                                                         //
    "  ValueError: Naming the first malformed document, on a CPU.\n"                                    //
    "Example:\n"                                                                                        //
    "  >>> engine = sz.SubdocumentsEngine(sz.Strings(['$..name']))\n"                                   //
    "  >>> out = bytearray(1)\n"                                                                        //
    "  >>> engine.contains(sz.Strings(['{\"id\": 1}', '{\"b\": {\"name\": \"c\"}}']), out)\n"           //
    "  >>> out[0]\n"                                                                                    //
    "  2";

static PyObject *SubdocumentsEngine_contains(SubdocumentsEngine *self, PyObject *const *args,
                                             Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "contains() takes 1 to 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const documents_object = args[0];
    PyObject *out_object = positional_args_count > 1 ? args[1] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL, *malformed_object = NULL, *overflow_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (out_object) {
                PyErr_SetString(PyExc_TypeError, "contains() got multiple values for argument 'out'");
                return NULL;
            }
            out_object = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "malformed") == 0) { malformed_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "overflow") == 0) { overflow_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "contains() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!out_object) {
        PyErr_SetString(PyExc_TypeError, "contains() needs an `out` buffer to write into");
        return NULL;
    }
    if (SubdocumentsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    SubdocumentsRound round;
    sz_strings_view_t documents;
    sz_stream_or_threads_t stream;
    if (sz_py_export_parallel_stream(stream_object, self->engine.capability, &stream) != 0) return NULL;
    if (sz_py_export_strings(documents_object, "documents", &documents) != 0) return NULL;

    Py_buffer out_view;
    if (sz_py_export_contiguous_buffer(out_object, "out", PyBUF_CONTIG, 1, sz_size_divide_round_up(documents.count, 8),
                                       &out_view) != 0)
        return NULL;

    if (SubdocumentsRound_open_(&round, self, workspace_object, malformed_object, overflow_object, &documents,
                                stream) != 0) {
        PyBuffer_Release(&out_view);
        return NULL;
    }
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubdocumentsRound_begin_(&round, capability, stream);
    if (status == sz_success_k)
        status = sz_parallel_subdocuments_contains(&self->engine, &documents, (sz_u1x8_t *)out_view.buf,
                                                   round.malformed, round.overflow, round.scratch.data,
                                                   round.scratch.bytes, stream);
    sz_py_workspace_end(&round.scratch, stream.handle);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&out_view);
    if (SubdocumentsRound_close_(&round, status, "contains()") != 0) return NULL;
    Py_RETURN_NONE;
}

static char const doc_SubdocumentsEngine_counts[] =                                                   //
    "counts(documents, out, *, stream=None, workspace=None, malformed=None, overflow=None) -> None\n" //
    "\n"                                                                                              //
    "Count the nodes of every document that some path selects, once per path, into `out`.\n"          //
    "\n"                                                                                              //
    "Args:\n"                                                                                         //
    "  documents (Strings): Documents to walk, from `Strings.to_tape` on a GPU.\n"                    //
    "  out (buffer): Writable 1-D buffer of pointer-width unsigned integers, one per document.\n"     //
    "  stream (Stream, optional): A stream of the engine's device, or None for the calling thread.\n" //
    "    A device engine enqueues there and returns, so `out` must be device-reachable\n"             //
    "    and read only after the caller joins the stream; a host engine takes only `Stream.cpu`.\n"   //
    "  workspace (buffer, optional): At least `workspace(...).device.smallest_bytes` for these\n"     //
    "    documents, which the call writes; a CPU call without one takes its own, a device call\n"     //
    "    without one refuses.\n"                                                                      //
    "  malformed (buffer, optional): One pointer-width word, written with the first malformed\n"      //
    "    document or len(documents) when none is; a device call needs it and only reports there.\n"   //
    "  overflow (buffer, optional): One pointer-width word, zero when the call ran whole; given\n"    //
    "    with `malformed`, and without them the binding raises for an overflow itself.\n"             //
    "Raises:\n"                                                                                       //
    "  ValueError: Naming the first malformed document, on a CPU.\n"                                  //
    "Example:\n"                                                                                      //
    "  >>> engine = sz.SubdocumentsEngine(sz.Strings(['$..name']))\n"                                 //
    "  >>> out = memoryview(bytearray(8)).cast('Q')\n"                                                //
    "  >>> engine.counts(sz.Strings(['{\"name\": \"a\", \"b\": {\"name\": \"c\"}}']), out)\n"         //
    "  >>> out[0]\n"                                                                                  //
    "  2";

static PyObject *SubdocumentsEngine_counts(SubdocumentsEngine *self, PyObject *const *args,
                                           Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "counts() takes 1 to 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const documents_object = args[0];
    PyObject *out_object = positional_args_count > 1 ? args[1] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL, *malformed_object = NULL, *overflow_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (out_object) {
                PyErr_SetString(PyExc_TypeError, "counts() got multiple values for argument 'out'");
                return NULL;
            }
            out_object = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "malformed") == 0) { malformed_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "overflow") == 0) { overflow_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "counts() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!out_object) {
        PyErr_SetString(PyExc_TypeError, "counts() needs an `out` buffer to write into");
        return NULL;
    }
    if (SubdocumentsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    SubdocumentsRound round;
    sz_strings_view_t documents;
    sz_stream_or_threads_t stream;
    if (sz_py_export_parallel_stream(stream_object, self->engine.capability, &stream) != 0) return NULL;
    if (sz_py_export_strings(documents_object, "documents", &documents) != 0) return NULL;

    sz_size_t const extents[1] = {documents.count};
    sz_size_t strides[1];
    Py_buffer out_view;
    if (sz_py_export_output_buffer(out_object, "out", (Py_ssize_t)sizeof(sz_size_t), 1, extents, &out_view, strides) !=
        0)
        return NULL;

    sz_size_t *const counts = (sz_size_t *)out_view.buf;
    if (SubdocumentsRound_open_(&round, self, workspace_object, malformed_object, overflow_object, &documents,
                                stream) != 0) {
        PyBuffer_Release(&out_view);
        return NULL;
    }
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubdocumentsRound_begin_(&round, capability, stream);
    if (status == sz_success_k)
        status = sz_parallel_subdocuments_counts(&self->engine, &documents, counts, strides[0], round.malformed,
                                                 round.overflow, round.scratch.data, round.scratch.bytes, stream);
    sz_py_workspace_end(&round.scratch, stream.handle);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&out_view);
    if (SubdocumentsRound_close_(&round, status, "counts()") != 0) return NULL;
    Py_RETURN_NONE;
}

static char const doc_SubdocumentsEngine_search[] =                                                        //
    "search(documents, matches, offsets, *, stream=None, workspace=None, malformed=None, overflow=None)\n" //
    "\n"                                                                                                   //
    "Locate every selected node, writing one row per match and one boundary per document.\n"               //
    "\n"                                                                                                   //
    "Matches come by document, then start offset, then path, so a container precedes what it holds.\n"     //
    "A capacity too small is not an error: `offsets` is filled either way, which is what sizes the next\n" //
    "call, and `Strings.matched` gathers the spans the rows locate.\n"                                     //
    "\n"                                                                                                   //
    "Args:\n"                                                                                              //
    "  documents (Strings): Documents to walk, from `Strings.to_tape` on a GPU.\n"                         //
    "  matches (buffer or None): Writable, fully contiguous 2-D buffer of pointer-width unsigned\n"        //
    "    integers, shaped `(capacity, 4)` - document index, path index, byte offset, byte length.\n"       //
    "    None makes the call a pure size query.\n"                                                         //
    "  offsets (buffer): Writable, contiguous 1-D buffer of pointer-width unsigned integers holding\n"     //
    "    len(documents) + 1 boundaries into `matches`, the last being the total.\n"                        //
    "  stream (Stream, optional): A stream of the engine's device, or None for the calling thread.\n"      //
    "    A device engine enqueues there and returns, so both buffers must be device-reachable\n"           //
    "    and read only after the caller joins the stream; a host engine takes only `Stream.cpu`.\n"        //
    "  workspace (buffer, optional): At least `workspace(...).device.smallest_bytes` for these\n"          //
    "    documents, which the call writes; a CPU call without one takes its own, a device call\n"          //
    "    without one refuses.\n"                                                                           //
    "  malformed (buffer, optional): One pointer-width word, written with the first malformed\n"           //
    "    document or len(documents) when none is; a device call needs it and only reports there.\n"        //
    "  overflow (buffer, optional): One pointer-width word, zero when the call ran whole; given\n"         //
    "    with `malformed`, and without them the binding raises for an overflow itself.\n"                  //
    "Raises:\n"                                                                                            //
    "  ValueError: Naming the first malformed document, on a CPU.\n"                                       //
    "Example:\n"                                                                                           //
    "  >>> engine = sz.SubdocumentsEngine(sz.Strings(['/a/b/text()']), format='xml')\n"                    //
    "  >>> matches = memoryview(bytearray(2 * 4 * 8)).cast('Q', (2, 4))\n"                                 //
    "  >>> offsets = memoryview(bytearray(2 * 8)).cast('Q')\n"                                             //
    "  >>> engine.search(sz.Strings(['<a><b>x</b><b>y</b></a>']), matches, offsets)\n"                     //
    "  >>> offsets[1]\n"                                                                                   //
    "  2";

static PyObject *SubdocumentsEngine_search(SubdocumentsEngine *self, PyObject *const *args,
                                           Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 3) {
        PyErr_Format(PyExc_TypeError, "search() takes 1 to 3 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const documents_object = args[0];
    PyObject *matches_object = positional_args_count > 1 ? args[1] : NULL;
    PyObject *offsets_object = positional_args_count > 2 ? args[2] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL, *malformed_object = NULL, *overflow_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "matches") == 0) {
            if (matches_object) {
                PyErr_SetString(PyExc_TypeError, "search() got multiple values for argument 'matches'");
                return NULL;
            }
            matches_object = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "offsets") == 0) {
            if (offsets_object) {
                PyErr_SetString(PyExc_TypeError, "search() got multiple values for argument 'offsets'");
                return NULL;
            }
            offsets_object = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "malformed") == 0) { malformed_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "overflow") == 0) { overflow_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "search() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!offsets_object) {
        PyErr_SetString(PyExc_TypeError, "search() needs an `offsets` buffer to write into");
        return NULL;
    }
    if (SubdocumentsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    SubdocumentsRound round;
    sz_strings_view_t documents;
    sz_stream_or_threads_t stream;
    if (sz_py_export_parallel_stream(stream_object, self->engine.capability, &stream) != 0) return NULL;
    if (sz_py_export_strings(documents_object, "documents", &documents) != 0) return NULL;

    // One match is four pointer-width fields back to back, so rows must be packed like the columns.
    sz_match_t *matches = STRINGZILLA_NULL;
    sz_size_t matches_capacity = 0;
    Py_buffer matches_view = {0};
    if (matches_object && matches_object != Py_None) {
        sz_size_t const matches_extents[2] = {0, 4};
        sz_size_t matches_strides[2];
        if (sz_py_export_output_buffer(matches_object, "matches", (Py_ssize_t)sizeof(sz_size_t), 2, matches_extents,
                                       &matches_view, matches_strides) != 0)
            return NULL;
        if (matches_strides[0] != 4 * sizeof(sz_size_t) || matches_strides[1] != sizeof(sz_size_t)) {
            PyErr_SetString(PyExc_ValueError, "matches rows must be contiguous, four fields wide");
            PyBuffer_Release(&matches_view);
            return NULL;
        }
        matches = (sz_match_t *)matches_view.buf;
        matches_capacity = (sz_size_t)matches_view.shape[0];
    }

    sz_size_t const offsets_extents[1] = {documents.count + 1};
    sz_size_t offsets_strides[1];
    Py_buffer offsets_view;
    if (sz_py_export_output_buffer(offsets_object, "offsets", (Py_ssize_t)sizeof(sz_size_t), 1, offsets_extents,
                                   &offsets_view, offsets_strides) != 0) {
        PyBuffer_Release(&matches_view);
        return NULL;
    }
    if (offsets_strides[0] != sizeof(sz_size_t)) {
        PyErr_SetString(PyExc_ValueError, "offsets must be contiguous");
        PyBuffer_Release(&offsets_view);
        PyBuffer_Release(&matches_view);
        return NULL;
    }

    sz_size_t *const offsets = (sz_size_t *)offsets_view.buf;
    if (SubdocumentsRound_open_(&round, self, workspace_object, malformed_object, overflow_object, &documents,
                                stream) != 0) {
        PyBuffer_Release(&offsets_view);
        PyBuffer_Release(&matches_view);
        return NULL;
    }
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubdocumentsRound_begin_(&round, capability, stream);
    if (status == sz_success_k)
        status = sz_parallel_subdocuments_search(&self->engine, &documents, matches, matches_capacity, offsets,
                                                 round.malformed, round.overflow, round.scratch.data,
                                                 round.scratch.bytes, stream);
    sz_py_workspace_end(&round.scratch, stream.handle);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&offsets_view);
    PyBuffer_Release(&matches_view);
    if (SubdocumentsRound_close_(&round, status, "search()") != 0) return NULL;
    Py_RETURN_NONE;
}

#pragma endregion Operations

#pragma region Type Registration

static char const doc_SubdocumentsEngine[] =                                                          //
    "SubdocumentsEngine(paths, format='json', *, capabilities=None, stream=None)\n"                   //
    "\n"                                                                                              //
    "Compile JSONPath or XPath queries once and pull what they select out of many documents.\n"       //
    "\n"                                                                                              //
    "Every document is walked once, whatever the path count, and no tree is built. A match spans\n"   //
    "the node's exact bytes: in JSON a string with its quotes, a number or literal, or a container\n" //
    "through its closing bracket; in XML an element, an attribute's value, or a text node.\n"         //
    "\n"                                                                                              //
    "Args:\n"                                                                                         //
    "  paths (Strings): RFC 9535 JSONPath queries, or for XML, XPath 1.0 location paths along\n"      //
    "    forward axes.\n"                                                                             //
    "  format (str, optional): 'json' or 'xml', the grammar of every document.\n"                     //
    "  capabilities (Capability, optional): A producer's mask, like capabilities_enabled_cuda(0),\n"  //
    "    defaulting to capabilities_enabled_cpu.\n"                                                   //
    "  stream (Stream, optional): A stream of that vendor, naming the device, or None\n"              //
    "    on the CPU.\n"                                                                               //
    "Raises:\n"                                                                                       //
    "  ValueError: Naming the first path that breaks its grammar or leaves the supported subset.\n"   //
    "Example:\n"                                                                                      //
    "  >>> engine = sz.SubdocumentsEngine(sz.Strings(['$.a[?@ > 1]']))\n"                             //
    "  >>> out = memoryview(bytearray(8)).cast('Q')\n"                                                //
    "  >>> engine.counts(sz.Strings(['{\"a\": [1, 2, 3]}']), out)\n"                                  //
    "  >>> out[0]\n"                                                                                  //
    "  2";

static PyMethodDef SubdocumentsEngine_methods[] = {
    {"workspace", (PyCFunction)SubdocumentsEngine_workspace, STRINGZILLA_METHOD_FLAGS,
     doc_SubdocumentsEngine_workspace},
    {"contains", (PyCFunction)SubdocumentsEngine_contains, STRINGZILLA_METHOD_FLAGS, doc_SubdocumentsEngine_contains},
    {"counts", (PyCFunction)SubdocumentsEngine_counts, STRINGZILLA_METHOD_FLAGS, doc_SubdocumentsEngine_counts},
    {"search", (PyCFunction)SubdocumentsEngine_search, STRINGZILLA_METHOD_FLAGS, doc_SubdocumentsEngine_search},
    {NULL, NULL, 0, NULL},
};

static PyMemberDef SubdocumentsEngine_members[] = {
    {"count", Py_T_UINT, offsetof(SubdocumentsEngine, engine.paths_count), Py_READONLY, "Paths the vocabulary holds."},
    {NULL, 0, 0, 0, NULL},
};

static PyObject *SubdocumentsEngine_get_nbytes(SubdocumentsEngine *self, void *closure) {
    sz_unused_(closure);
    return PyLong_FromSize_t(self->engine.tables.bytes + self->engine.regex.tables.bytes);
}

static PyGetSetDef SubdocumentsEngine_getset[] = {
    {"capabilities", sz_py_engine_capabilities, NULL, "The Capability every round runs with.",
     (void *)offsetof(SubdocumentsEngine, engine.capability)},
    {"nbytes", (getter)SubdocumentsEngine_get_nbytes, NULL,
     "Bytes of the prepared blocks, the filters' patterns included.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

PyTypeObject *SubdocumentsEngineType;

static PyType_Slot SubdocumentsEngineType_slots[] = {
    {Py_tp_doc, (void *)doc_SubdocumentsEngine},         {Py_tp_new, (void *)PyType_GenericNew},
    {Py_tp_init, (void *)SubdocumentsEngine_init},       {Py_tp_dealloc, (void *)SubdocumentsEngine_dealloc},
    {Py_tp_methods, (void *)SubdocumentsEngine_methods}, {Py_tp_members, (void *)SubdocumentsEngine_members},
    {Py_tp_getset, (void *)SubdocumentsEngine_getset},   {0, NULL},
};

PyType_Spec SubdocumentsEngineType_spec = {
    .name = "stringzilla.SubdocumentsEngine",
    .basicsize = sizeof(SubdocumentsEngine),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = SubdocumentsEngineType_slots,
};

#pragma endregion Type Registration
