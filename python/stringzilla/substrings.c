/**
 *  @file python/stringzilla/substrings.c
 *  @author Ash Vardanian
 *  @date August 8, 2026
 *  @brief Multi-pattern substring search over one compiled vocabulary.
 */
#include "stringzilla.h" // `sz_status_t`, `sz_py_workspace_t`

/** A vocabulary compiled once into an automaton, streamed over many collections of haystacks. */
typedef struct {
    PyObject ob_base;

    /** Owned; freed in @c tp_dealloc, rebuilt by a second @c __init__. */
    sz_substrings_engine_t engine;

    /** Rounds walking the engine now, each on its own workspace, which a rebuild must wait out. */
    sz_size_t rounds;

    /** Guards @c engine against a rebuild and @c rounds. */
    sz_py_mutex_t mutex;
} SubstringsEngine;

#pragma region Construction

/** Reads whether both sides are folded before they meet, or compared byte for byte. */
static int parse_case_sensitivity_(PyObject *sensitivity_obj, sz_case_sensitivity_t *result) {
    if (!sensitivity_obj || sensitivity_obj == Py_None) {
        *result = sz_cased_k;
        return 0;
    }
    if (!PyUnicode_Check(sensitivity_obj)) {
        PyErr_SetString(PyExc_TypeError, "case_sensitivity must be a string");
        return -1;
    }
    if (PyUnicode_CompareWithASCIIString(sensitivity_obj, "cased") == 0) {
        *result = sz_cased_k;
        return 0;
    }
    if (PyUnicode_CompareWithASCIIString(sensitivity_obj, "uncased") == 0) {
        *result = sz_uncased_k;
        return 0;
    }
    PyErr_SetString(PyExc_ValueError, "Unknown case sensitivity, expected 'cased' or 'uncased'");
    return -1;
}

/** Reads how matches that share bytes resolve, which is also what the workspace is sized for. */
static int parse_overlap_policy_(PyObject *policy_obj, sz_substrings_overlap_policy_t *result) {
    if (!policy_obj || policy_obj == Py_None) {
        *result = sz_substrings_overlapping_k;
        return 0;
    }
    if (!PyUnicode_Check(policy_obj)) {
        PyErr_SetString(PyExc_TypeError, "overlap_policy must be a string");
        return -1;
    }
    if (PyUnicode_CompareWithASCIIString(policy_obj, "overlapping") == 0) {
        *result = sz_substrings_overlapping_k;
        return 0;
    }
    if (PyUnicode_CompareWithASCIIString(policy_obj, "leftmost-longest") == 0) {
        *result = sz_substrings_leftmost_longest_k;
        return 0;
    }
    if (PyUnicode_CompareWithASCIIString(policy_obj, "leftmost-first") == 0) {
        *result = sz_substrings_leftmost_first_k;
        return 0;
    }
    PyErr_SetString(PyExc_ValueError,
                    "Unknown overlap policy, expected 'overlapping', 'leftmost-longest', or 'leftmost-first'");
    return -1;
}

/** Reads a non-negative size, leaving @p result at @p fallback when the argument is absent. */
static int parse_optional_size_(PyObject *size_obj, char const *name, sz_size_t fallback, sz_size_t *result) {
    if (!size_obj || size_obj == Py_None) {
        *result = fallback;
        return 0;
    }
    if (!PyLong_Check(size_obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be an int or None", name);
        return -1;
    }
    *result = (sz_size_t)PyLong_AsSize_t(size_obj);
    if (PyErr_Occurred()) return -1;
    return 0;
}

static void SubstringsEngine_dealloc(SubstringsEngine *self) {
    sz_substrings_engine_free(&self->engine, STRINGZILLA_NULL);
    sz_py_mutex_close_(&self->mutex);
    sz_py_free_(self);
}

static int SubstringsEngine_init(SubstringsEngine *self, PyObject *args, PyObject *kwargs) {
    Py_ssize_t const positional_count = args ? PyTuple_Size(args) : 0;
    if (positional_count < 1 || positional_count > 5) {
        PyErr_Format(PyExc_TypeError, "SubstringsEngine() takes 1 to 5 positional arguments, got %zd",
                     positional_count);
        return -1;
    }
    PyObject *const needles_obj = PyTuple_GetItem(args, 0);
    PyObject *case_sensitivity_obj = positional_count > 1 ? PyTuple_GetItem(args, 1) : NULL;
    PyObject *overlap_policy_obj = positional_count > 2 ? PyTuple_GetItem(args, 2) : NULL;
    PyObject *hot_states_obj = positional_count > 3 ? PyTuple_GetItem(args, 3) : NULL;
    PyObject *matches_budget_obj = positional_count > 4 ? PyTuple_GetItem(args, 4) : NULL;
    PyObject *haystacks_budget_object = NULL, *capabilities_object = NULL, *stream_object = NULL;
    if (kwargs) {
        Py_ssize_t keyword_cursor = 0;
        PyObject *key = NULL, *value = NULL;
        while (PyDict_Next(kwargs, &keyword_cursor, &key, &value)) {
            if (PyUnicode_CompareWithASCIIString(key, "case_sensitivity") == 0) {
                if (case_sensitivity_obj) {
                    PyErr_SetString(PyExc_TypeError,
                                    "SubstringsEngine() got multiple values for argument 'case_sensitivity'");
                    return -1;
                }
                case_sensitivity_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "overlap_policy") == 0) {
                if (overlap_policy_obj) {
                    PyErr_SetString(PyExc_TypeError,
                                    "SubstringsEngine() got multiple values for argument 'overlap_policy'");
                    return -1;
                }
                overlap_policy_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "hot_states") == 0) {
                if (hot_states_obj) {
                    PyErr_SetString(PyExc_TypeError,
                                    "SubstringsEngine() got multiple values for argument 'hot_states'");
                    return -1;
                }
                hot_states_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "matches_budget") == 0) {
                if (matches_budget_obj) {
                    PyErr_SetString(PyExc_TypeError,
                                    "SubstringsEngine() got multiple values for argument 'matches_budget'");
                    return -1;
                }
                matches_budget_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "haystacks_budget") == 0) {
                haystacks_budget_object = value;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
            else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
            else {
                PyErr_Format(PyExc_TypeError, "SubstringsEngine() got an unexpected keyword argument '%U'", key);
                return -1;
            }
        }
    }

    sz_strings_view_t needles;
    sz_case_sensitivity_t case_sensitivity;
    sz_substrings_overlap_policy_t overlap_policy;
    sz_size_t hot_states = 0, matches_budget = 0, haystacks_budget = 0;
    sz_capability_t capabilities;
    sz_stream_t stream;
    if (sz_py_export_strings(needles_obj, "needles", &needles) != 0) return -1;
    if (parse_case_sensitivity_(case_sensitivity_obj, &case_sensitivity) != 0) return -1;
    if (parse_overlap_policy_(overlap_policy_obj, &overlap_policy) != 0) return -1;
    if (parse_optional_size_(hot_states_obj, "hot_states", STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, &hot_states) != 0)
        return -1;
    if (parse_optional_size_(matches_budget_obj, "matches_budget", 0, &matches_budget) != 0) return -1;
    if (parse_optional_size_(haystacks_budget_object, "haystacks_budget", 0, &haystacks_budget) != 0) return -1;
    if (sz_py_export_engine_placement(capabilities_object, stream_object, &capabilities, &stream) != 0) return -1;
    if (sz_py_mutex_open_(&self->mutex) != 0) return -1;

    sz_status_t status = sz_success_k;
    sz_size_t busy;
    Py_BEGIN_ALLOW_THREADS;
    sz_py_mutex_lock_(&self->mutex);
    busy = self->rounds;
    if (!busy) {
        sz_substrings_engine_free(&self->engine, STRINGZILLA_NULL);
        status = sz_substrings_engine_init(&self->engine, &needles, case_sensitivity, overlap_policy, hot_states,
                                           matches_budget, haystacks_budget, capabilities, STRINGZILLA_NULL, stream);
    }
    sz_py_mutex_unlock_(&self->mutex);
    Py_END_ALLOW_THREADS;
    if (busy) {
        PyErr_SetString(PyExc_RuntimeError, "SubstringsEngine() cannot rebuild while another thread walks it");
        return -1;
    }
    if (status != sz_success_k) {
        sz_py_raise_status(status, "SubstringsEngine()");
        return -1;
    }
    return 0;
}

#pragma endregion Construction

#pragma region Operations

/** Refuses a verb called on an object whose vocabulary was never compiled. */
static int SubstringsEngine_ready_(SubstringsEngine *self) {
    if (self->engine.memory) return 0;
    PyErr_SetString(PyExc_ValueError, "SubstringsEngine holds no compiled vocabulary");
    return -1;
}

/** One round's overflow word and its count in @c SubstringsEngine.rounds, beside the workspace the
 *  shared helper binds or allocates. */
typedef struct {
    sz_py_workspace_t scratch;

    /** Bytes the round's workspace takes, before the helper aligns it. */
    sz_size_t needed;

    Py_buffer overflow_view;

    /** Where the round writes its overflow: the caller's word, @c read, or the allocated word. */
    sz_size_t *overflow;

    /** The word a device round writes when the caller passed none, which the binding reads back. */
    sz_size_t *allocated_overflow;
    sz_allocator_t allocator;

    /** The overflow this binding reads once the round is done, when the caller passed no word. */
    sz_size_t read;

    /** Whether the verb writes an overflow word, the round counts in @c SubstringsEngine.rounds,
     *  and the caller passed the word. */
    sz_bool_t emits, counted, caller_overflow;
} SubstringsRound;

/** Binds a verb's optional @p workspace_object and @p overflow_object for @p haystacks_count
 *  haystacks, refusing a short workspace, and a device round given a workspace but no overflow
 *  word, as it returns before the device writes one. Holds the GIL. */
static int SubstringsRound_open_(SubstringsRound *round, SubstringsEngine *self, PyObject *workspace_object,
                                 PyObject *overflow_object, sz_bool_t emits, sz_capability_t capability,
                                 sz_size_t haystacks_count, sz_stream_t stream) {
    memset(round, 0, sizeof(*round));
    round->overflow = &round->read, round->emits = emits;
    sz_bool_t const has_overflow = overflow_object && overflow_object != Py_None;
    if (emits && workspace_object && workspace_object != Py_None && !has_overflow && capability > sz_cap_cpus_k) {
        PyErr_SetString(PyExc_TypeError, "a device round given a `workspace` needs an `overflow` word as well");
        return -1;
    }
    if (!sz_py_workspace_open(&round->scratch, workspace_object, capability)) return -1;
    // No tier sizes by the haystacks' bytes, and summing them would migrate a device tape's pages.
    sz_py_mutex_lock_(&self->mutex);
    sz_status_t const status = sz_substrings_workspace(&self->engine, haystacks_count, 0, &round->needed, stream);
    sz_py_mutex_unlock_(&self->mutex);
    if (status != sz_success_k) sz_py_raise_status(status, "workspace");
    else if (round->scratch.view.obj && round->scratch.bytes < sz_py_workspace_span(round->needed))
        PyErr_Format(PyExc_ValueError, "workspace needs at least %zu bytes, got %zu",
                     (size_t)sz_py_workspace_span(round->needed), (size_t)round->scratch.bytes);
    else if (has_overflow &&
             sz_py_export_contiguous_buffer(overflow_object, "overflow", PyBUF_CONTIG, (Py_ssize_t)sizeof(sz_size_t), 1,
                                            &round->overflow_view) != 0)
        round->overflow_view.obj = NULL;
    else {
        if (has_overflow) round->overflow = (sz_size_t *)round->overflow_view.buf, round->caller_overflow = sz_true_k;
        return 0;
    }
    sz_py_workspace_close(&round->scratch);
    return -1;
}

/** Copies the engine out for the round, then takes its workspace from the helper and, on a device
 *  without the caller's word, an overflow word of its own. Called without the GIL. */
static sz_status_t SubstringsRound_begin_(SubstringsRound *round, SubstringsEngine *self, sz_capability_t capability,
                                          sz_stream_t stream, sz_substrings_engine_t *engine) {
    sz_status_t status = sz_success_k;
    sz_py_mutex_lock_(&self->mutex);
    // Another thread may have rebuilt the engine for another vendor since this call began.
    if (stream && sz_py_vendor_(self->engine.capability) != sz_py_vendor_(capability))
        status = sz_device_code_mismatch_k;
    *engine = self->engine;
    round->counted = status == sz_success_k ? sz_true_k : sz_false_k;
    self->rounds += round->counted;
    sz_py_mutex_unlock_(&self->mutex);
    if (status == sz_success_k)
        status = sz_py_workspace_begin(&round->scratch, round->needed, engine->capability, stream);
    if (status != sz_success_k || !round->emits || round->caller_overflow || engine->capability <= sz_cap_cpus_k)
        return status;
    status = sz_allocator_init_unified_best(&round->allocator, engine->capability);
    if (status != sz_success_k) return status;
    round->allocated_overflow = (sz_size_t *)round->allocator.allocate(sizeof(sz_size_t), round->allocator.handle,
                                                                       stream);
    if (!round->allocated_overflow) return sz_bad_alloc_k;
    round->overflow = round->allocated_overflow;
    return sz_success_k;
}

/** Joins a device round whose overflow word the binding owns and reads it back, then frees what the
 *  round allocated. Called without the GIL. */
static sz_status_t SubstringsRound_end_(SubstringsRound *round, SubstringsEngine *self, sz_capability_t capability,
                                        sz_stream_t stream, sz_status_t status) {
    if (round->allocated_overflow) {
        if (status == sz_success_k) status = sz_stream_synchronize_best(capability, stream);
        if (status == sz_success_k) round->read = *round->allocated_overflow;
        round->allocator.free(round->allocated_overflow, sizeof(sz_size_t), round->allocator.handle, stream);
    }
    sz_py_workspace_end(&round->scratch, stream);
    if (round->counted) {
        sz_py_mutex_lock_(&self->mutex);
        --self->rounds;
        sz_py_mutex_unlock_(&self->mutex);
    }
    return status;
}

/** Releases the round's buffers and raises for a failed @p status, or for an overrun the binding
 *  read itself, which leaves the outputs undefined. Holds the GIL. */
static int SubstringsRound_close_(SubstringsRound *round, sz_status_t status, char const *context) {
    sz_py_workspace_close(&round->scratch);
    PyBuffer_Release(&round->overflow_view);
    if (status != sz_success_k) {
        sz_py_raise_status(status, context);
        return -1;
    }
    if (round->caller_overflow || !round->read) return 0;
    PyErr_Format(PyExc_RuntimeError,
                 "%s found %zu matches past the engine's matches_budget, so its outputs are undefined; " //
                 "rebuild the engine with a larger matches_budget",
                 context, (size_t)round->read);
    return -1;
}

static char const doc_SubstringsEngine_workspace_bytes[] =                                         //
    "workspace_bytes(haystacks_count, haystacks_bytes=0, *, stream=None) -> int\n"                 //
    "\n"                                                                                           //
    "Bytes of the `workspace=` that every verb takes for up to that many haystacks of that many\n" //
    "bytes together, from those sizes alone. One size serves every verb, and no call joins.\n"     //
    "\n"                                                                                           //
    "Example:\n"                                                                                   //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['he', 'she']))\n"                              //
    "  >>> engine.workspace_bytes(2, 9) > 0\n"                                                     //
    "  True";

static PyObject *SubstringsEngine_workspace_bytes(SubstringsEngine *self, PyObject *const *args,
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
        if (PyUnicode_CompareWithASCIIString(key, "haystacks_bytes") == 0) { bytes_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "workspace_bytes() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (SubstringsEngine_ready_(self) != 0) return NULL;
    sz_size_t haystacks_count = 0, haystacks_bytes = 0, workspace_bytes = 0;
    sz_stream_t stream = NULL;
    if (!sz_py_export_optional_size(count_object, "haystacks_count", 0, &haystacks_count)) return NULL;
    if (!sz_py_export_optional_size(bytes_object, "haystacks_bytes", 0, &haystacks_bytes)) return NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    sz_status_t status;
    sz_py_mutex_lock_(&self->mutex);
    status = sz_substrings_workspace(&self->engine, haystacks_count, haystacks_bytes, &workspace_bytes, stream);
    sz_py_mutex_unlock_(&self->mutex);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "workspace_bytes()");
        return NULL;
    }
    return PyLong_FromSize_t(sz_py_workspace_span(workspace_bytes));
}

static char const doc_SubstringsEngine_contains[] =                                                  //
    "contains(haystacks, out, *, stream=None, workspace=None) -> None\n"                             //
    "\n"                                                                                             //
    "Mark which haystacks hold a needle, one bit per haystack, eight to a byte, the lowest first.\n" //
    "\n"                                                                                             //
    "Args:\n"                                                                                        //
    "  haystacks (Strings): Texts to search, from `Strings.copy` on a GPU.\n"                        //
    "  out (buffer): Writable 1-D buffer of (len(haystacks) + 7) // 8 bytes.\n"                      //
    "  stream (int, optional): A stream of the engine's device as an integer, or None.\n"            //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"    //
    "    least `workspace_bytes(len(haystacks))`. With it the call allocates nothing and, on a\n"    //
    "    GPU, enqueues and returns; without it the call allocates that much itself, and on a GPU\n"  //
    "    waits on the device to free it.\n"                                                          //
    "Example:\n"                                                                                     //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['he', 'she']))\n"                                //
    "  >>> out = bytearray(1)\n"                                                                     //
    "  >>> engine.contains(sz.Strings(['hershey', 'sky', 'she']), out)\n"                            //
    "  >>> out[0]\n"                                                                                 //
    "  5";

static PyObject *SubstringsEngine_contains(SubstringsEngine *self, PyObject *const *args,
                                           Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "contains() takes 1 to 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const haystacks_obj = args[0];
    PyObject *out_obj = positional_args_count > 1 ? args[1] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (out_obj) {
                PyErr_SetString(PyExc_TypeError, "contains() got multiple values for argument 'out'");
                return NULL;
            }
            out_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "contains() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!out_obj) {
        PyErr_SetString(PyExc_TypeError, "contains() needs an `out` buffer to write into");
        return NULL;
    }
    if (SubstringsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    sz_strings_view_t haystacks;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    if (sz_py_export_strings(haystacks_obj, "haystacks", &haystacks) != 0) return NULL;

    Py_buffer out_view;
    if (sz_py_export_contiguous_buffer(out_obj, "out", PyBUF_CONTIG, 1, sz_size_divide_round_up(haystacks.count, 8),
                                       &out_view) != 0)
        return NULL;

    SubstringsRound round;
    if (SubstringsRound_open_(&round, self, workspace_object, NULL, sz_false_k, capability, haystacks.count, stream) !=
        0) {
        PyBuffer_Release(&out_view);
        return NULL;
    }
    sz_substrings_engine_t engine;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubstringsRound_begin_(&round, self, capability, stream, &engine);
    if (status == sz_success_k)
        status = sz_substrings_contains(&engine, &haystacks, (sz_u1x8_t *)out_view.buf, round.scratch.data,
                                        round.scratch.bytes, stream);
    status = SubstringsRound_end_(&round, self, capability, stream, status);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&out_view);
    if (SubstringsRound_close_(&round, status, "contains()") != 0) return NULL;
    Py_RETURN_NONE;
}

static char const doc_SubstringsEngine_counts[] =                                                   //
    "counts(haystacks, out, *, stream=None, workspace=None, overflow=None) -> None\n"               //
    "\n"                                                                                            //
    "Count the matches of every needle in every haystack, into `out`.\n"                            //
    "\n"                                                                                            //
    "Args:\n"                                                                                       //
    "  haystacks (Strings): Texts to search, from `Strings.copy` on a GPU.\n"                       //
    "  out (buffer): Writable 1-D buffer of pointer-width unsigned integers, one per haystack.\n"   //
    "  stream (int, optional): A stream of the engine's device as an integer, or None.\n"           //
    "    A device engine enqueues there, so `out` must be device-reachable; a host engine\n"        //
    "    raises BufferError.\n"                                                                     //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"   //
    "    least `workspace_bytes(len(haystacks))`. With it the call allocates nothing and, on a\n"   //
    "    GPU, enqueues and returns; without it the call allocates that much itself, and on a GPU\n" //
    "    waits on the device to free it.\n"                                                         //
    "  overflow (buffer, optional): Writable 1-D buffer of one pointer-width unsigned integer,\n"   //
    "    device-reachable on a device, receiving the matches a device round found past the\n"       //
    "    engine's matches_budget, zero when all fit, which leave the outputs undefined. Without\n"  //
    "    it such a round raises RuntimeError, and a device call given a `workspace` needs it.\n"    //
    "Example:\n"                                                                                    //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['he', 'she']))\n"                               //
    "  >>> out = memoryview(bytearray(8)).cast('Q')\n"                                              //
    "  >>> workspace = bytearray(engine.workspace_bytes(1, 7))\n"                                   //
    "  >>> engine.counts(sz.Strings(['hershey']), out, workspace=workspace)\n"                      //
    "  >>> out[0]\n"                                                                                //
    "  3";

static PyObject *SubstringsEngine_counts(SubstringsEngine *self, PyObject *const *args,
                                         Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "counts() takes 1 to 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const haystacks_obj = args[0];
    PyObject *out_obj = positional_args_count > 1 ? args[1] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL, *overflow_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (out_obj) {
                PyErr_SetString(PyExc_TypeError, "counts() got multiple values for argument 'out'");
                return NULL;
            }
            out_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "overflow") == 0) { overflow_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "counts() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!out_obj) {
        PyErr_SetString(PyExc_TypeError, "counts() needs an `out` buffer to write into");
        return NULL;
    }
    if (SubstringsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    sz_strings_view_t haystacks;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    if (sz_py_export_strings(haystacks_obj, "haystacks", &haystacks) != 0) return NULL;

    sz_size_t const extents[1] = {haystacks.count};
    sz_size_t strides[1];
    Py_buffer out_view;
    if (sz_py_export_output_buffer(out_obj, "out", (Py_ssize_t)sizeof(sz_size_t), 1, extents, &out_view, strides) != 0)
        return NULL;

    SubstringsRound round;
    if (SubstringsRound_open_(&round, self, workspace_object, overflow_object, sz_true_k, capability, haystacks.count,
                              stream) != 0) {
        PyBuffer_Release(&out_view);
        return NULL;
    }
    sz_size_t *const counts = (sz_size_t *)out_view.buf;
    sz_substrings_engine_t engine;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubstringsRound_begin_(&round, self, capability, stream, &engine);
    if (status == sz_success_k)
        status = sz_substrings_counts(&engine, &haystacks, counts, strides[0], round.overflow, round.scratch.data,
                                      round.scratch.bytes, stream);
    status = SubstringsRound_end_(&round, self, capability, stream, status);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&out_view);
    if (SubstringsRound_close_(&round, status, "counts()") != 0) return NULL;
    Py_RETURN_NONE;
}

static char const doc_SubstringsEngine_find[] =                                                        //
    "find(haystacks, matches, offsets, *, stream=None, workspace=None, overflow=None) -> None\n"       //
    "\n"                                                                                               //
    "Locate every match, writing one row per match and one boundary per haystack.\n"                   //
    "\n"                                                                                               //
    "A capacity too small is not an error: the leading matches are written and `offsets` is filled\n"  //
    "either way, which is what sizes the next call.\n"                                                 //
    "\n"                                                                                               //
    "Args:\n"                                                                                          //
    "  haystacks (Strings): Texts to search, from `Strings.copy` on a GPU.\n"                          //
    "  matches (buffer or None): Writable, fully contiguous 2-D buffer of pointer-width unsigned\n"    //
    "    integers, shaped `(capacity, 4)` - haystack index, needle index, byte offset, byte length.\n" //
    "    None makes the call a pure size query.\n"                                                     //
    "  offsets (buffer): Writable, contiguous 1-D buffer of pointer-width unsigned integers holding\n" //
    "    len(haystacks) + 1 boundaries into `matches`, the last being the total after the cover.\n"    //
    "  stream (int, optional): A stream of the engine's device as an integer, or None.\n"              //
    "    A device engine enqueues there, so both buffers must be device-reachable; a host engine\n"    //
    "    raises BufferError.\n"                                                                        //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"      //
    "    least `workspace_bytes(len(haystacks))`. With it the call allocates nothing and, on a\n"      //
    "    GPU, enqueues and returns; without it the call allocates that much itself, and on a GPU\n"    //
    "    waits on the device to free it.\n"                                                            //
    "  overflow (buffer, optional): Writable 1-D buffer of one pointer-width unsigned integer,\n"      //
    "    device-reachable on a device, receiving the matches a device round found past the\n"          //
    "    engine's matches_budget, zero when all fit, which leave the outputs undefined. Without\n"     //
    "    it such a round raises RuntimeError, and a device call given a `workspace` needs it.\n"       //
    "Example:\n"                                                                                       //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['he', 'she']))\n"                                  //
    "  >>> matches = memoryview(bytearray(3 * 4 * 8)).cast('Q', (3, 4))\n"                             //
    "  >>> offsets = memoryview(bytearray(2 * 8)).cast('Q')\n"                                         //
    "  >>> engine.find(sz.Strings(['hershey']), matches, offsets)\n"                                   //
    "  >>> offsets[1]\n"                                                                               //
    "  3";

static PyObject *SubstringsEngine_find(SubstringsEngine *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                       PyObject *args_names_tuple) {
    if (positional_args_count < 1 || positional_args_count > 3) {
        PyErr_Format(PyExc_TypeError, "find() takes 1 to 3 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const haystacks_obj = args[0];
    PyObject *matches_obj = positional_args_count > 1 ? args[1] : NULL;
    PyObject *offsets_obj = positional_args_count > 2 ? args[2] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL, *overflow_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "matches") == 0) {
            if (matches_obj) {
                PyErr_SetString(PyExc_TypeError, "find() got multiple values for argument 'matches'");
                return NULL;
            }
            matches_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "offsets") == 0) {
            if (offsets_obj) {
                PyErr_SetString(PyExc_TypeError, "find() got multiple values for argument 'offsets'");
                return NULL;
            }
            offsets_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "overflow") == 0) { overflow_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "find() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!offsets_obj) {
        PyErr_SetString(PyExc_TypeError, "find() needs an `offsets` buffer to write into");
        return NULL;
    }
    if (SubstringsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    sz_strings_view_t haystacks;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    if (sz_py_export_strings(haystacks_obj, "haystacks", &haystacks) != 0) return NULL;

    // One match is four pointer-width fields back to back, so the rows have to be packed as well as the columns.
    sz_match_t *matches = STRINGZILLA_NULL;
    sz_size_t matches_capacity = 0;
    Py_buffer matches_view;
    sz_bool_t have_matches = sz_false_k;
    if (matches_obj && matches_obj != Py_None) {
        sz_size_t const matches_extents[2] = {0, 4};
        sz_size_t matches_strides[2];
        if (sz_py_export_output_buffer(matches_obj, "matches", (Py_ssize_t)sizeof(sz_size_t), 2, matches_extents,
                                       &matches_view, matches_strides) != 0)
            return NULL;
        if (matches_strides[0] != 4 * sizeof(sz_size_t) || matches_strides[1] != sizeof(sz_size_t)) {
            PyErr_SetString(PyExc_ValueError, "matches rows must be contiguous, four fields wide");
            PyBuffer_Release(&matches_view);
            return NULL;
        }
        matches = (sz_match_t *)matches_view.buf;
        matches_capacity = (sz_size_t)matches_view.shape[0];
        have_matches = sz_true_k;
    }

    sz_size_t const offsets_extents[1] = {haystacks.count + 1};
    sz_size_t offsets_strides[1];
    Py_buffer offsets_view;
    if (sz_py_export_output_buffer(offsets_obj, "offsets", (Py_ssize_t)sizeof(sz_size_t), 1, offsets_extents,
                                   &offsets_view, offsets_strides) != 0) {
        if (have_matches) PyBuffer_Release(&matches_view);
        return NULL;
    }
    if (offsets_strides[0] != sizeof(sz_size_t)) {
        PyErr_SetString(PyExc_ValueError, "offsets must be contiguous");
        PyBuffer_Release(&offsets_view);
        if (have_matches) PyBuffer_Release(&matches_view);
        return NULL;
    }

    SubstringsRound round;
    if (SubstringsRound_open_(&round, self, workspace_object, overflow_object, sz_true_k, capability, haystacks.count,
                              stream) != 0) {
        PyBuffer_Release(&offsets_view);
        if (have_matches) PyBuffer_Release(&matches_view);
        return NULL;
    }
    sz_size_t *const offsets = (sz_size_t *)offsets_view.buf;
    sz_substrings_engine_t engine;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubstringsRound_begin_(&round, self, capability, stream, &engine);
    if (status == sz_success_k)
        status = sz_substrings_find(&engine, &haystacks, matches, matches_capacity, offsets, round.overflow,
                                    round.scratch.data, round.scratch.bytes, stream);
    status = SubstringsRound_end_(&round, self, capability, stream, status);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&offsets_view);
    if (have_matches) PyBuffer_Release(&matches_view);
    if (SubstringsRound_close_(&round, status, "find()") != 0) return NULL;
    Py_RETURN_NONE;
}

static char const doc_SubstringsEngine_replace[] =                                                       //
    "replace(haystacks, replacements, target, offsets, *, stream=None, workspace=None, overflow=None)\n" //
    "\n"                                                                                                 //
    "Rewrite every haystack into one target buffer, one replacement per needle.\n"                       //
    "\n"                                                                                                 //
    "Needs a leftmost policy, since a substitution over matches that share bytes is not a function.\n"   //
    "A target too small is not an error: it receives the rewrite's leading bytes, and `offsets` is\n"    //
    "filled either way, which is what sizes the next call.\n"                                            //
    "\n"                                                                                                 //
    "Args:\n"                                                                                            //
    "  haystacks (Strings): Texts to rewrite, from `Strings.copy` on a GPU.\n"                           //
    "  replacements (Strings): One replacement per needle; an empty one deletes the match. On a GPU\n"   //
    "    engine, from `Strings.copy` too.\n"                                                             //
    "  target (buffer or None): Writable, contiguous byte buffer; None makes the call a size query.\n"   //
    "  offsets (buffer): Writable, contiguous 1-D buffer of pointer-width unsigned integers holding\n"   //
    "    len(haystacks) + 1 rewritten boundaries, the last being the total.\n"                           //
    "  stream (int, optional): A stream of the engine's device as an integer, or None.\n"                //
    "    A device engine enqueues there, so both buffers must be device-reachable; a host engine\n"      //
    "    raises BufferError.\n"                                                                          //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"        //
    "    least `workspace_bytes(len(haystacks))`. With it the call allocates nothing and, on a\n"        //
    "    GPU, enqueues and returns; without it the call allocates that much itself, and on a GPU\n"      //
    "    waits on the device to free it.\n"                                                              //
    "  overflow (buffer, optional): Writable 1-D buffer of one pointer-width unsigned integer,\n"        //
    "    device-reachable on a device, receiving the matches a device round found past the\n"            //
    "    engine's matches_budget, zero when all fit, which leave the outputs undefined. Without\n"       //
    "    it such a round raises RuntimeError, and a device call given a `workspace` needs it.\n"         //
    "Example:\n"                                                                                         //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['he', 'she']), overlap_policy='leftmost-longest')\n" //
    "  >>> target = memoryview(bytearray(16))\n"                                                         //
    "  >>> offsets = memoryview(bytearray(2 * 8)).cast('Q')\n"                                           //
    "  >>> engine.replace(sz.Strings(['hershey']), sz.Strings(['HE', 'SHE']), target, offsets)\n"        //
    "  >>> bytes(target[offsets[0]:offsets[1]])\n"                                                       //
    "  b'HErSHEy'";

static PyObject *SubstringsEngine_replace(SubstringsEngine *self, PyObject *const *args,
                                          Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 2 || positional_args_count > 4) {
        PyErr_Format(PyExc_TypeError, "replace() takes 2 to 4 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *const haystacks_obj = args[0];
    PyObject *const replacements_obj = args[1];
    PyObject *target_object = positional_args_count > 2 ? args[2] : NULL;
    PyObject *offsets_obj = positional_args_count > 3 ? args[3] : NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL, *overflow_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "target") == 0) {
            if (target_object) {
                PyErr_SetString(PyExc_TypeError, "replace() got multiple values for argument 'target'");
                return NULL;
            }
            target_object = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "offsets") == 0) {
            if (offsets_obj) {
                PyErr_SetString(PyExc_TypeError, "replace() got multiple values for argument 'offsets'");
                return NULL;
            }
            offsets_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "overflow") == 0) { overflow_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "replace() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!offsets_obj) {
        PyErr_SetString(PyExc_TypeError, "replace() needs an `offsets` buffer to write into");
        return NULL;
    }
    if (SubstringsEngine_ready_(self) != 0) return NULL;

    sz_capability_t const capability = self->engine.capability;
    sz_strings_view_t haystacks, replacements;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    if (sz_py_export_strings(haystacks_obj, "haystacks", &haystacks) != 0) return NULL;
    if (sz_py_export_strings(replacements_obj, "replacements", &replacements) != 0) return NULL;

    sz_ptr_t target = STRINGZILLA_NULL;
    sz_size_t target_capacity = 0;
    Py_buffer target_view;
    sz_bool_t have_target = sz_false_k;
    if (target_object && target_object != Py_None) {
        sz_size_t const target_extents[1] = {0};
        sz_size_t target_strides[1];
        int const export_status = sz_py_export_output_buffer(target_object, "target", 1, 1, target_extents,
                                                             &target_view, target_strides);
        if (export_status != 0) return NULL;
        if (target_strides[0] != 1) {
            PyErr_SetString(PyExc_ValueError, "target must be contiguous");
            PyBuffer_Release(&target_view);
            return NULL;
        }
        target = (sz_ptr_t)target_view.buf;
        target_capacity = (sz_size_t)target_view.len;
        have_target = sz_true_k;
    }

    sz_size_t const offsets_extents[1] = {haystacks.count + 1};
    sz_size_t offsets_strides[1];
    Py_buffer offsets_view;
    if (sz_py_export_output_buffer(offsets_obj, "offsets", (Py_ssize_t)sizeof(sz_size_t), 1, offsets_extents,
                                   &offsets_view, offsets_strides) != 0) {
        if (have_target) PyBuffer_Release(&target_view);
        return NULL;
    }
    if (offsets_strides[0] != sizeof(sz_size_t)) {
        PyErr_SetString(PyExc_ValueError, "offsets must be contiguous");
        PyBuffer_Release(&offsets_view);
        if (have_target) PyBuffer_Release(&target_view);
        return NULL;
    }

    SubstringsRound round;
    if (SubstringsRound_open_(&round, self, workspace_object, overflow_object, sz_true_k, capability, haystacks.count,
                              stream) != 0) {
        PyBuffer_Release(&offsets_view);
        if (have_target) PyBuffer_Release(&target_view);
        return NULL;
    }
    sz_size_t *const offsets = (sz_size_t *)offsets_view.buf;
    sz_substrings_engine_t engine;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubstringsRound_begin_(&round, self, capability, stream, &engine);
    if (status == sz_success_k)
        status = sz_substrings_replace(&engine, &haystacks, &replacements, target, target_capacity, offsets,
                                       round.overflow, round.scratch.data, round.scratch.bytes, stream);
    status = SubstringsRound_end_(&round, self, capability, stream, status);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&offsets_view);
    if (have_target) PyBuffer_Release(&target_view);
    if (SubstringsRound_close_(&round, status, "replace()") != 0) return NULL;
    Py_RETURN_NONE;
}

static char const doc_SubstringsEngine_bm25_scores[] =                                                  //
    "bm25_scores(haystacks, needle_weights, out, *, document_lengths=None, "                            //
    "term_frequency_saturation=1.2, length_normalization=0.75, "                                        //
    "average_document_length=0.0, stream=None, workspace=None) -> None\n"                               //
    "\n"                                                                                                //
    "Score every haystack against the vocabulary, which is the query, into `out`.\n"                    //
    "\n"                                                                                                //
    "Term frequencies are raw overlapping counts, so the engine's own overlap policy does not apply.\n" //
    "\n"                                                                                                //
    "Args:\n"                                                                                           //
    "  haystacks (Strings): Documents to score, from `Strings.copy` on a GPU.\n"                        //
    "  needle_weights (buffer): One 32-bit float IDF or boost per needle.\n"                            //
    "  out (buffer): Writable 1-D buffer of 32-bit floats, one score per haystack.\n"                   //
    "  document_lengths (buffer, optional): One 32-bit float length per haystack; byte lengths\n"       //
    "    when None.\n"                                                                                  //
    "  term_frequency_saturation (float, optional): The literature's k1.\n"                             //
    "  length_normalization (float, optional): The literature's b, in [0, 1].\n"                        //
    "  average_document_length (float, optional): Corpus-wide mean of the lengths above; required\n"    //
    "    whenever length_normalization is positive.\n"                                                  //
    "  stream (int, optional): A stream of the engine's device as an integer, or None.\n"               //
    "    A device engine enqueues there, so `out` must be device-reachable; a host engine\n"            //
    "    raises BufferError.\n"                                                                         //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `workspace_bytes(len(haystacks))`. With it the call allocates nothing and, on a\n"       //
    "    GPU, enqueues and returns; without it the call allocates that much itself, and on a GPU\n"     //
    "    waits on the device to free it.\n"                                                             //
    "Example:\n"                                                                                        //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['cat', 'dog']))\n"                                  //
    "  >>> weights = memoryview(bytearray(2 * 4)).cast('f')\n"                                          //
    "  >>> weights[0], weights[1] = 1.0, 1.0\n"                                                         //
    "  >>> out = memoryview(bytearray(2 * 4)).cast('f')\n"                                              //
    "  >>> engine.bm25_scores(sz.Strings(['cat and dog', 'nothing here']), weights, out,\n"             //
    "  ...                    average_document_length=10.0)\n"                                          //
    "  >>> out[1]\n"                                                                                    //
    "  0.0";

static PyObject *SubstringsEngine_bm25_scores(SubstringsEngine *self, PyObject *const *args,
                                              Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    if (positional_args_count < 2 || positional_args_count > 3) {
        PyErr_Format(PyExc_TypeError, "bm25_scores() takes 2 to 3 positional arguments, got %zd",
                     positional_args_count);
        return NULL;
    }
    PyObject *const haystacks_obj = args[0];
    PyObject *const weights_obj = args[1];
    PyObject *out_obj = positional_args_count > 2 ? args[2] : NULL;
    PyObject *lengths_obj = NULL, *saturation_obj = NULL, *normalization_obj = NULL, *average_obj = NULL;
    PyObject *stream_object = NULL, *workspace_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject *const value = args[positional_args_count + keyword_index];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (out_obj) {
                PyErr_SetString(PyExc_TypeError, "bm25_scores() got multiple values for argument 'out'");
                return NULL;
            }
            out_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "document_lengths") == 0) { lengths_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "term_frequency_saturation") == 0) { saturation_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "length_normalization") == 0) { normalization_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "average_document_length") == 0) { average_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) { stream_object = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) { workspace_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "bm25_scores() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    if (!out_obj) {
        PyErr_SetString(PyExc_TypeError, "bm25_scores() needs an `out` buffer to write into");
        return NULL;
    }
    if (SubstringsEngine_ready_(self) != 0) return NULL;

    sz_substrings_bm25_t parameters;
    parameters.term_frequency_saturation = 1.2f;
    parameters.length_normalization = 0.75f;
    parameters.average_document_length = 0.0f;
    if (saturation_obj) {
        double const value = PyFloat_AsDouble(saturation_obj);
        if (PyErr_Occurred()) return NULL;
        parameters.term_frequency_saturation = (sz_f32_t)value;
    }
    if (normalization_obj) {
        double const value = PyFloat_AsDouble(normalization_obj);
        if (PyErr_Occurred()) return NULL;
        parameters.length_normalization = (sz_f32_t)value;
    }
    if (average_obj) {
        double const value = PyFloat_AsDouble(average_obj);
        if (PyErr_Occurred()) return NULL;
        parameters.average_document_length = (sz_f32_t)value;
    }

    sz_capability_t const capability = self->engine.capability;
    sz_size_t const needles_count = self->engine.needles_count;
    sz_strings_view_t haystacks;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    if (sz_py_export_strings(haystacks_obj, "haystacks", &haystacks) != 0) return NULL;

    Py_buffer weights_view;
    if (sz_py_export_contiguous_buffer(weights_obj, "needle_weights", PyBUF_CONTIG_RO, (Py_ssize_t)sizeof(sz_f32_t),
                                       needles_count, &weights_view) != 0)
        return NULL;

    sz_f32_t const *lengths = STRINGZILLA_NULL;
    Py_buffer lengths_view;
    sz_bool_t have_lengths = sz_false_k;
    if (lengths_obj && lengths_obj != Py_None) {
        if (sz_py_export_contiguous_buffer(lengths_obj, "document_lengths", PyBUF_CONTIG_RO,
                                           (Py_ssize_t)sizeof(sz_f32_t), haystacks.count, &lengths_view) != 0) {
            PyBuffer_Release(&weights_view);
            return NULL;
        }
        lengths = (sz_f32_t const *)lengths_view.buf;
        have_lengths = sz_true_k;
    }

    sz_size_t const extents[1] = {haystacks.count};
    sz_size_t strides[1];
    Py_buffer out_view;
    if (sz_py_export_output_buffer(out_obj, "out", (Py_ssize_t)sizeof(sz_f32_t), 1, extents, &out_view, strides) != 0) {
        if (have_lengths) PyBuffer_Release(&lengths_view);
        PyBuffer_Release(&weights_view);
        return NULL;
    }

    SubstringsRound round;
    if (SubstringsRound_open_(&round, self, workspace_object, NULL, sz_false_k, capability, haystacks.count, stream) !=
        0) {
        PyBuffer_Release(&out_view);
        if (have_lengths) PyBuffer_Release(&lengths_view);
        PyBuffer_Release(&weights_view);
        return NULL;
    }
    sz_f32_t const *const weights = (sz_f32_t const *)weights_view.buf;
    sz_f32_t *const scores = (sz_f32_t *)out_view.buf;
    sz_substrings_engine_t engine;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = SubstringsRound_begin_(&round, self, capability, stream, &engine);
    // Another thread may have rebuilt the engine for another vocabulary meanwhile.
    if (status == sz_success_k && engine.needles_count != needles_count) status = sz_unexpected_dimensions_k;
    if (status == sz_success_k)
        status = sz_substrings_bm25_scores(&engine, &haystacks, lengths, &parameters, weights, scores, strides[0],
                                           round.scratch.data, round.scratch.bytes, stream);
    status = SubstringsRound_end_(&round, self, capability, stream, status);
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&out_view);
    if (have_lengths) PyBuffer_Release(&lengths_view);
    PyBuffer_Release(&weights_view);
    if (SubstringsRound_close_(&round, status, "bm25_scores()") != 0) return NULL;
    Py_RETURN_NONE;
}

#pragma endregion Operations

#pragma region Type Registration

static char const doc_SubstringsEngine[] =                                                              //
    "SubstringsEngine(needles, case_sensitivity='cased', overlap_policy='overlapping', "                //
    "hot_states=None, matches_budget=0, *, haystacks_budget=0, capabilities=None, "                     //
    "stream=None)\n"                                                                                    //
    "\n"                                                                                                //
    "Compile a vocabulary once and stream many collections of haystacks through it.\n"                  //
    "\n"                                                                                                //
    "One Aho-Corasick pass answers every needle at once, whatever the vocabulary size.\n"               //
    "\n"                                                                                                //
    "Args:\n"                                                                                           //
    "  needles (Strings): The vocabulary to compile; an empty needle is refused.\n"                     //
    "  case_sensitivity (str, optional): 'cased' matches bytes, 'uncased' folds both sides.\n"          //
    "  overlap_policy (str, optional): 'overlapping', 'leftmost-longest', or 'leftmost-first'.\n"       //
    "  hot_states (int, optional): States kept in the dense hot rows; None sizes them automatically.\n" //
    "  matches_budget (int, optional): Matches one round may emit before any cover, read by a\n"        //
    "    device tier only, which raises or reports in `overflow` the matches past it.\n"                //
    "  haystacks_budget (int, optional): Haystacks one round may carry, read by a device tier only.\n"  //
    "  capabilities (Capability, optional): A producer's mask, like capabilities_enabled_cuda(0),\n"    //
    "    defaulting to capabilities_enabled_cpu().\n"                                                   //
    "  stream (int, optional): A stream of that vendor as an integer, naming the device, or None\n"     //
    "    for the default.\n"                                                                            //
    "Example:\n"                                                                                        //
    "  >>> engine = sz.SubstringsEngine(sz.Strings(['he', 'she']), case_sensitivity='cased')\n"         //
    "  >>> out = memoryview(bytearray(8)).cast('Q')\n"                                                  //
    "  >>> engine.counts(sz.Strings(['hershey']), out)\n"                                               //
    "  >>> out[0]\n"                                                                                    //
    "  3";

static PyMethodDef SubstringsEngine_methods[] = {
    {"contains", (PyCFunction)SubstringsEngine_contains, STRINGZILLA_METHOD_FLAGS, doc_SubstringsEngine_contains},
    {"counts", (PyCFunction)SubstringsEngine_counts, STRINGZILLA_METHOD_FLAGS, doc_SubstringsEngine_counts},
    {"find", (PyCFunction)SubstringsEngine_find, STRINGZILLA_METHOD_FLAGS, doc_SubstringsEngine_find},
    {"replace", (PyCFunction)SubstringsEngine_replace, STRINGZILLA_METHOD_FLAGS, doc_SubstringsEngine_replace},
    {"bm25_scores", (PyCFunction)SubstringsEngine_bm25_scores, STRINGZILLA_METHOD_FLAGS,
     doc_SubstringsEngine_bm25_scores},
    {"workspace_bytes", (PyCFunction)SubstringsEngine_workspace_bytes, STRINGZILLA_METHOD_FLAGS,
     doc_SubstringsEngine_workspace_bytes},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *SubstringsEngineType;

static PyType_Slot SubstringsEngineType_slots[] = {
    {Py_tp_doc, (void *)doc_SubstringsEngine},         {Py_tp_new, (void *)PyType_GenericNew},
    {Py_tp_init, (void *)SubstringsEngine_init},       {Py_tp_dealloc, (void *)SubstringsEngine_dealloc},
    {Py_tp_methods, (void *)SubstringsEngine_methods}, {0, NULL},
};

PyType_Spec SubstringsEngineType_spec = {
    .name = "stringzilla.SubstringsEngine",
    .basicsize = sizeof(SubstringsEngine),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = SubstringsEngineType_slots,
};

#pragma endregion Type Registration
