/**
 *  @file python/stringzilla/stringzilla.c
 *  @author Ash Vardanian
 *  @date September 2, 2023
 *  @brief The module-init glue: @c PyModuleDef, type registration, and @c PyInit_stringzilla.
 *
 *  - Doesn't use PyBind11, NanoBind, Boost.Python, or any other high-level libs, only CPython API.
 *  - To minimize latency this implementation avoids @c PyArg_ParseTupleAndKeywords calls.
 *  - Reimplements all of the @c str functionality in C as a @c String type.
 *  - Provides a @c Strings class for collections of strings on one Apache Arrow-style tape.
 *
 *  Pandas doesn't provide a C API, and even in 2.0 the Apache Arrow representation is opt-in, not
 *  the default. The PyCapsule protocol, together with the @b __arrow_c_array__ dunder methods, can
 *  be used to extract strings.
 *
 *  This module exports C functions via a @c PyCapsule of @c PyAPI, for another extension to import:
 *  - @c sz_py_export_string_like.
 *  - @c sz_py_export_strings_as_view.
 *  - @c sz_py_export_strings_as_u32tape.
 *  - @c sz_py_export_strings_as_u64tape.
 *
 *  Function Naming Convention:
 *  - `String_like_*`: Functions callable both as module-level functions and as member methods.
 *  - `String_*`: Functions that are member-only methods or have simpler calling conventions.
 *
 *  This translation unit owns the module-init glue - @c PyModuleDef, the type-registration table,
 *  and @c PyInit_stringzilla - plus the argument plumbing the three engine files share. The struct
 *  layouts of @c File, @c String, and @c Strings and the @c PyTypeObject forward declarations every
 *  domain file needs live in @c stringzilla.h; the domains are split across @c shared.c, @c file.c,
 *  @c string.c, @c strings.c, @c hash.c, @c cipher.c, @c find.c, @c compare.c, @c sort.c,
 *  @c intersect.c, @c levenshtein.c, @c ngrams.c, @c substrings.c, and the @c utf8_*.c files.
 *
 *  @see PyArrow arrays: https://arrow.apache.org/docs/python/generated/pyarrow.array.html
 */
#include "stringzilla.h" // `STRINGZILLA_METHOD_FLAGS`, `sz_py_workspace_t`

/**
 *  @brief The function table an importing extension reads out of the @c _sz_py_api capsule.
 *
 *  An importer carries its own copy of this layout and casts the capsule pointer to it, so the two
 *  must stay identical: a field added, removed, or reordered on one side alone makes the other
 *  misread memory with no diagnostic, since the capsule carries no version tag. The same holds for
 *  the 32-byte @c sz_strings_view_t, so an importer builds against the same headers.
 */
typedef struct PyAPI {
    sz_bool_t (*sz_py_export_string_like)(PyObject *, sz_cptr_t *, sz_size_t *);
    sz_bool_t (*sz_py_export_strings_as_view)(PyObject *, sz_strings_view_t *);
    sz_bool_t (*sz_py_export_strings_as_u32tape)(PyObject *, sz_cptr_t *, sz_u32_t const **, sz_size_t *);
    sz_bool_t (*sz_py_export_strings_as_u64tape)(PyObject *, sz_cptr_t *, sz_u64_t const **, sz_size_t *);
} PyAPI;

#pragma region Capabilities

/** The @c stringzilla.Capability flags class every capability query speaks, built at import. */
static PyObject *capability_type = NULL;

/** The @c stringzilla.MemoryKind enum of every @c memory= argument, built once at import. */
static PyObject *memory_kind_type = NULL;
static char const *const memory_kind_names[] = {"PINNED", "DEVICE", "UNIFIED"};
static sz_py_allocator_init_t const memory_kind_allocators[] = {
    sz_allocator_init_pinned_best, sz_allocator_init_device_best, sz_allocator_init_unified_best};
enum { memory_kinds_count_k = sizeof(memory_kind_names) / sizeof(memory_kind_names[0]) };

int sz_py_export_capabilities(PyObject *capabilities_object, sz_capability_t *capabilities) {
    if (!capabilities_object || capabilities_object == Py_None) {
        *capabilities = sz_cap_cpus_k;
        return 0;
    }
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return -1;
    if (bits & sz_cap_gpus_k) {
        PyErr_SetString(PyExc_BufferError, "this call runs on the CPU only, and got a GPU capability");
        return -1;
    }
    *capabilities = (sz_capability_t)bits;
    return 0;
}

int sz_py_export_method_capabilities(PyObject *const *args, Py_ssize_t positional_args_count,
                                     PyObject *args_names_tuple, Py_ssize_t positional_expected, char const *name,
                                     sz_capability_t *capabilities) {
    if (positional_args_count != positional_expected) {
        PyErr_Format(PyExc_TypeError, "%s() takes %zd positional arguments, got %zd", name, positional_expected,
                     positional_args_count);
        return -1;
    }
    PyObject *capabilities_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        if (PyUnicode_CompareWithASCIIString(key, "capabilities") != 0) {
            PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument '%U'", name, key);
            return -1;
        }
        capabilities_object = args[positional_args_count + keyword_index];
    }
    return sz_py_export_capabilities(capabilities_object, capabilities);
}

static PyObject *capability_from_mask_(sz_capability_t capabilities) {
    PyObject *bits = PyLong_FromUnsignedLongLong((unsigned long long)capabilities);
    if (!bits) return NULL;
    PyObject *capability = PyObject_CallFunctionObjArgs(capability_type, bits, NULL);
    Py_DECREF(bits);
    return capability;
}

PyObject *sz_py_engine_capabilities(PyObject *engine, void *offset) {
    return capability_from_mask_(*(sz_capability_t const *)sz_advance_bytes_const_(engine, (sz_size_t)offset));
}

sz_py_allocator_init_t sz_py_export_memory_kind(PyObject *memory_object) {
    if (!memory_object || memory_object == Py_None) return sz_allocator_init_pinned_best;
    int const is_memory_kind = PyObject_IsInstance(memory_object, memory_kind_type);
    if (is_memory_kind < 0) return NULL;
    long const kind = is_memory_kind ? PyLong_AsLong(memory_object) : -1;
    if (kind >= 0 && kind < memory_kinds_count_k) return memory_kind_allocators[kind];
    if (!PyErr_Occurred()) PyErr_Format(PyExc_TypeError, "memory must be a MemoryKind, got %R", memory_object);
    return NULL;
}

PyThreadState *sz_py_free_begin_(sz_allocator_t const *allocator) {
    sz_allocator_t heap;
    sz_status_t const status = sz_allocator_init_pinned_best(&heap, sz_cap_serial_k);
    return status == sz_success_k && allocator->free == heap.free ? NULL : PyEval_SaveThread();
}

int sz_py_export_engine_placement(PyObject *capabilities_object, PyObject *stream_object, sz_capability_t *capabilities,
                                  sz_stream_t *stream) {
    *capabilities = sz_cap_cpus_k;
    if (capabilities_object && capabilities_object != Py_None) {
        unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
        if (bits == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        *capabilities = (sz_capability_t)bits;
    }
    if (sz_py_export_stream(stream_object, stream) != 0) return -1;
    // Dispatch picks the group of the highest bit, so only a mask below every GPU's runs on the CPU
    if (*capabilities >= sz_cap_cuda_k) {
        if (*stream) return 0;
        if (stream_object && stream_object != Py_None)
            PyErr_SetString(PyExc_BufferError, "a CPU stream can't run a call on a GPU");
        else sz_py_raise_status(sz_missing_gpu_k, "a GPU capability without a stream");
        return -1;
    }
    if (*stream) {
        PyErr_SetString(PyExc_BufferError, "CPU capabilities take no stream");
        return -1;
    }
    return 0;
}

/** Wraps what one capability query reported, raising the status of a query that failed. */
static PyObject *capabilities_reported_(sz_status_t status, sz_capability_t capabilities, char const *context) {
    if (status != sz_success_k) {
        sz_py_raise_status(status, context);
        return NULL;
    }
    return capability_from_mask_(capabilities);
}

/** One GPU producer's device count, zero rather than an error without its runtime or kernels. */
static PyObject *devices_counted_(sz_status_t (*count_devices)(sz_size_t *), char const *context) {
    sz_size_t count = 0;
    sz_status_t const status = count_devices(&count);
    if (status == sz_success_k || status == sz_missing_gpu_k) return PyLong_FromSize_t(count);
    sz_py_raise_status(status, context);
    return NULL;
}

/** One GPU producer's capabilities of the device numbered @p ordinal_object, raising ValueError
 *  past the last one. */
static PyObject *capabilities_of_ordinal_(sz_status_t (*query)(sz_size_t, sz_capability_t *), PyObject *ordinal_object,
                                          char const *context) {
    Py_ssize_t const ordinal = PyLong_AsSsize_t(ordinal_object);
    if (ordinal == -1 && PyErr_Occurred()) return NULL;
    if (ordinal < 0)
        return PyErr_Format(PyExc_ValueError, "%s: ordinal must be non-negative, got %zd", context, ordinal);
    sz_capability_t capabilities = 0;
    sz_status_t const status = query((sz_size_t)ordinal, &capabilities);
    if (status == sz_missing_gpu_k)
        return PyErr_Format(PyExc_ValueError, "%s: no device %zd in this process", context, ordinal);
    return capabilities_reported_(status, capabilities, context);
}

/** One producer's capabilities that take no ordinal. */
static PyObject *capabilities_read_(sz_status_t (*query)(sz_capability_t *), char const *context) {
    sz_capability_t capabilities = 0;
    sz_status_t const status = query(&capabilities);
    return capabilities_reported_(status, capabilities, context);
}

/** A GPU stream that owns its handle, or a CPU one with a null handle and its thread count. */
typedef struct {
    PyObject ob_base;
    sz_stream_t handle;
    void (*free)(sz_stream_t);
    sz_size_t threads;
} Stream;

static PyTypeObject *StreamType;

/** Wraps the stream record @p handle as a @c stringzilla.Stream of @p type, freeing it with
 *  @p release if that fails. */
static PyObject *stream_wrapped_(PyObject *type, sz_stream_t handle, void (*release)(sz_stream_t)) {
    Stream *const wrapped = PyObject_New(Stream, (PyTypeObject *)type);
    if (!wrapped) {
        release(handle);
        return NULL;
    }
    wrapped->handle = handle, wrapped->free = release, wrapped->threads = 1;
    return (PyObject *)wrapped;
}

/** One GPU producer's new stream on the device numbered @p ordinal_object, raising ValueError past
 *  the last one. */
static PyObject *stream_created_(PyObject *type, sz_status_t (*init)(sz_size_t, sz_stream_t *),
                                 void (*release)(sz_stream_t), PyObject *ordinal_object, char const *context) {
    Py_ssize_t const ordinal = PyLong_AsSsize_t(ordinal_object);
    if (ordinal == -1 && PyErr_Occurred()) return NULL;
    if (ordinal < 0)
        return PyErr_Format(PyExc_ValueError, "%s: ordinal must be non-negative, got %zd", context, ordinal);
    sz_stream_t stream = NULL;
    sz_status_t const status = init((sz_size_t)ordinal, &stream);
    if (status == sz_success_k) return stream_wrapped_(type, stream, release);
    if (status == sz_missing_gpu_k)
        return PyErr_Format(PyExc_ValueError, "%s: no device %zd in this process", context, ordinal);
    sz_py_raise_status(status, context);
    return NULL;
}

/** One GPU producer's stream over the vendor stream @p args name after the ordinal of its device,
 *  raising ValueError past the last one; the caller keeps owning that stream. */
static PyObject *stream_adopted_(PyObject *type, sz_status_t (*adopt)(sz_size_t, void *, sz_stream_t *),
                                 void (*release)(sz_stream_t), PyObject *const *args, Py_ssize_t args_count,
                                 char const *context) {
    if (args_count != 2)
        return PyErr_Format(PyExc_TypeError, "%s takes an ordinal and a handle, got %zd arguments", context,
                            args_count);
    Py_ssize_t const ordinal = PyLong_AsSsize_t(args[0]);
    if (ordinal == -1 && PyErr_Occurred()) return NULL;
    if (ordinal < 0)
        return PyErr_Format(PyExc_ValueError, "%s: ordinal must be non-negative, got %zd", context, ordinal);
    void *const handle = PyLong_AsVoidPtr(args[1]);
    if (!handle && PyErr_Occurred()) return NULL;
    sz_stream_t stream = NULL;
    sz_status_t const status = adopt((sz_size_t)ordinal, handle, &stream);
    if (status == sz_success_k) return stream_wrapped_(type, stream, release);
    if (status == sz_missing_gpu_k)
        return PyErr_Format(PyExc_ValueError, "%s: no device %zd in this process", context, ordinal);
    sz_py_raise_status(status, context);
    return NULL;
}

static char const doc_configure_thread_cpu[] =                                     //
    "Prepare the calling thread for kernels of `capabilities`.\n\n"                //
    "Call it on every thread that runs kernels, before the first of them.\n\n"     //
    "Args:\n"                                                                      //
    "    capabilities (Capability): The mask kernels on this thread run with.\n\n" //
    "Signature:\n"                                                                 //
    "    >>> def configure_thread_cpu(capabilities, /) -> None: ...";

static PyObject *configure_thread_cpu(PyObject *unused_module, PyObject *capabilities) {
    sz_unused_(unused_module);
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    sz_status_t const status = sz_configure_thread_cpu((sz_capability_t)bits);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "configure_thread_cpu()");
        return NULL;
    }
    Py_RETURN_NONE;
}

static char const doc_count_devices_gpu[] =                                                          //
    "Count the devices of one GPU vendor this process sees: `count_devices_cuda`, and the `_rocm`\n" //
    "and `_metal` ones alike.\n\n"                                                                   //
    "Returns:\n"                                                                                     //
    "    int: Zero when no device of that vendor answers, or this build lacks its kernels.\n\n"      //
    "Signature:\n"                                                                                   //
    "    >>> def count_devices_cuda() -> int: ...";

static char const doc_capabilities_detected_gpu[] =                                                  //
    "Get the capabilities a GPU can execute, by its runtime's ordinal, whether or not the kernels\n" //
    "were compiled in: `capabilities_detected_cuda`, and the `_rocm` and `_metal` ones alike.\n\n"   //
    "Returns:\n"                                                                                     //
    "    Capability: GPU bits sit above every member, so they print as a number.\n\n"                //
    "Raises:\n"                                                                                      //
    "    ValueError: No device with that ordinal answers.\n\n"                                       //
    "Signature:\n"                                                                                   //
    "    >>> def capabilities_detected_cuda(ordinal, /) -> sz.Capability: ...";

static char const doc_capabilities_compiled_gpu[] =                                                     //
    "Get the capabilities whose kernels this binary holds code for that a GPU runs, by its runtime's\n" //
    "ordinal, whether or not it offers them: `capabilities_compiled_cuda`, and the `_rocm` and\n"       //
    "`_metal` ones alike.\n\n"                                                                          //
    "Raises:\n"                                                                                         //
    "    ValueError: No device with that ordinal answers.\n\n"                                          //
    "Signature:\n"                                                                                      //
    "    >>> def capabilities_compiled_cuda(ordinal, /) -> sz.Capability: ...";

static char const doc_capabilities_enabled_gpu[] =                                                       //
    "Get the capabilities kernels run with on a GPU, by its runtime's ordinal, both detected and\n"      //
    "compiled: `capabilities_enabled_cuda`, and the `_rocm` and `_metal` ones alike. Engines,\n"         //
    "`Strings.to_tape` and `stream_synchronize` take this mask, which names the vendor, and a stream,\n" //
    "which names the device.\n\n"                                                                        //
    "Raises:\n"                                                                                          //
    "    ValueError: No device with that ordinal answers.\n\n"                                           //
    "Signature:\n"                                                                                       //
    "    >>> def capabilities_enabled_cuda(ordinal, /) -> sz.Capability: ...";

static PyObject *count_devices_cuda(PyObject *unused_module, PyObject *unused_args) {
    sz_unused_(unused_module);
    sz_unused_(unused_args);
    return devices_counted_(sz_count_devices_cuda, "count_devices_cuda()");
}

static PyObject *capabilities_detected_cuda(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_detected_cuda, ordinal, "capabilities_detected_cuda()");
}

static PyObject *capabilities_compiled_cuda(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_compiled_cuda, ordinal, "capabilities_compiled_cuda()");
}

static PyObject *capabilities_enabled_cuda(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_enabled_cuda, ordinal, "capabilities_enabled_cuda()");
}

static PyObject *count_devices_rocm(PyObject *unused_module, PyObject *unused_args) {
    sz_unused_(unused_module);
    sz_unused_(unused_args);
    return devices_counted_(sz_count_devices_rocm, "count_devices_rocm()");
}

static PyObject *capabilities_detected_rocm(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_detected_rocm, ordinal, "capabilities_detected_rocm()");
}

static PyObject *capabilities_compiled_rocm(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_compiled_rocm, ordinal, "capabilities_compiled_rocm()");
}

static PyObject *capabilities_enabled_rocm(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_enabled_rocm, ordinal, "capabilities_enabled_rocm()");
}

static PyObject *count_devices_metal(PyObject *unused_module, PyObject *unused_args) {
    sz_unused_(unused_module);
    sz_unused_(unused_args);
    return devices_counted_(sz_count_devices_metal, "count_devices_metal()");
}

static PyObject *capabilities_detected_metal(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_detected_metal, ordinal, "capabilities_detected_metal()");
}

static PyObject *capabilities_compiled_metal(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_compiled_metal, ordinal, "capabilities_compiled_metal()");
}

static PyObject *capabilities_enabled_metal(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return capabilities_of_ordinal_(sz_capabilities_enabled_metal, ordinal, "capabilities_enabled_metal()");
}

static char const doc_stream_synchronize[] =                                                             //
    "Wait for everything enqueued on one stream, releasing the GIL meanwhile.\n\n"                       //
    "A GPU engine's verbs enqueue and return, so their outputs are read, and their inputs freed, only\n" //
    "after this returns. Returns at once for CPU capabilities.\n\n"                                      //
    "Args:\n"                                                                                            //
    "    capabilities (Capability): A producer's mask, which names the vendor.\n"                        //
    "    stream (Stream, optional): A stream of that vendor, or None on the CPU.\n\n"                    //
    "Raises:\n"                                                                                          //
    "    BufferError: The stream belongs to another device.\n"                                           //
    "    RuntimeError: A launch on the stream failed, or the device does not answer.\n\n"                //
    "Signature:\n"                                                                                       //
    "    >>> def stream_synchronize(capabilities, stream=None) -> None: ...";

static PyObject *module_stream_synchronize(PyObject *unused_module, PyObject *const *args,
                                           Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    sz_unused_(unused_module);
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "stream_synchronize() takes at most 2 positional arguments, got %zd",
                     positional_args_count);
        return NULL;
    }
    PyObject *capabilities_object = positional_args_count > 0 ? args[0] : NULL;
    PyObject *stream_object = positional_args_count > 1 ? args[1] : NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject **slot = PyUnicode_CompareWithASCIIString(key, "capabilities") == 0 ? &capabilities_object
                          : PyUnicode_CompareWithASCIIString(key, "stream") == 0     ? &stream_object
                                                                                     : NULL;
        if (!slot)
            return PyErr_Format(PyExc_TypeError, "stream_synchronize() got an unexpected keyword argument '%U'", key);
        if (*slot)
            return PyErr_Format(PyExc_TypeError, "stream_synchronize() got multiple values for argument '%U'", key);
        *slot = args[positional_args_count + keyword_index];
    }
    if (!capabilities_object) {
        PyErr_SetString(PyExc_TypeError, "stream_synchronize() missing required argument 'capabilities'");
        return NULL;
    }
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = sz_stream_synchronize_best((sz_capability_t)bits, stream);
    Py_END_ALLOW_THREADS;
    if (status != sz_success_k) {
        sz_py_raise_status(status, "stream_synchronize()");
        return NULL;
    }
    Py_RETURN_NONE;
}

static char const doc_Stream[] =                                                                     //
    "A stream on one device, freed with this object once its work is done, for every `stream=`.\n\n" //
    "A GPU vendor opens it by the ordinal its runtime numbers the device with, and the CPU by its\n" //
    "threads. Verbs only enqueue on a GPU stream, but finish on a CPU one before they return.\n"     //
    "One that adopts a vendor stream leaves it to the caller and frees only its own record.\n\n"     //
    "Signature:\n"                                                                                   //
    "    >>> class Stream:\n"                                                                        //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def cpu(cls, threads=0, /) -> Stream: ...\n"                                        //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def cuda(cls, ordinal, /) -> Stream: ...\n"                                         //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def rocm(cls, ordinal, /) -> Stream: ...\n"                                         //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def metal(cls, ordinal, /) -> Stream: ...\n"                                        //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def adopt_cuda(cls, ordinal, handle, /) -> Stream: ...\n"                           //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def adopt_rocm(cls, ordinal, handle, /) -> Stream: ...\n"                           //
    "    ...     @classmethod\n"                                                                     //
    "    ...     def adopt_metal(cls, ordinal, handle, /) -> Stream: ...";

static char const doc_Stream_cpu[] =                                                              //
    "Open a stream that splits each call's strings over CPU threads.\n\n"                         //
    "A call given no stream runs on the calling thread alone. Outputs match for any count, but\n" //
    "`search`, `replace` and `extract` walk the strings twice when more than one runs.\n\n"       //
    "Args:\n"                                                                                     //
    "    threads (int): The most threads a call runs on, or 0 for every core allowed.\n\n"        //
    "Example:\n"                                                                                  //
    "    >>> engine = sz.LevenshteinEngine(sz.Strings(['hello']))\n"                              //
    "    >>> out = memoryview(bytearray(16)).cast('Q', (1, 2))\n"                                 //
    "    >>> engine.distances(sz.Strings(['hallo', 'help']), out, stream=sz.Stream.cpu(2))\n"     //
    "    >>> out.tolist()\n"                                                                      //
    "    [[1, 2]]";

static char const doc_Stream_open[] =                                                       //
    "Open a stream on one device of this vendor, raising ValueError past the last one.\n\n" //
    "Args:\n"                                                                               //
    "    ordinal (int): The device's index, as its vendor's runtime numbers them.";

static char const doc_Stream_adopt[] =                                                              //
    "Wrap a stream another library made, which stays its owner's and must outlive this object.\n\n" //
    "Raises ValueError past the last device of this vendor.\n\n"                                    //
    "Args:\n"                                                                                       //
    "    ordinal (int): The device the stream belongs to, as its vendor's runtime numbers them.\n"  //
    "    handle (int): The `cudaStream_t`, `hipStream_t` or `id<MTLCommandQueue>` pointer,\n"       //
    "        or 0 for the default stream of that device, a new queue on Metal.\n\n"                 //
    "Example:\n"                                                                                    //
    "    >>> sz.Stream.adopt_cuda(0, torch.cuda.current_stream().cuda_stream)  # doctest: +SKIP";

static void stream_free_cpu_(sz_stream_t stream) { sz_unused_(stream); }

static PyObject *Stream_cpu(PyObject *type, PyObject *const *args, Py_ssize_t args_count) {
    if (args_count > 1)
        return PyErr_Format(PyExc_TypeError, "Stream.cpu() takes at most 1 argument, got %zd", args_count);
    Py_ssize_t const threads = args_count ? PyLong_AsSsize_t(args[0]) : 0;
    if (threads == -1 && PyErr_Occurred()) return NULL;
    if (threads < 0)
        return PyErr_Format(PyExc_ValueError, "Stream.cpu(): threads must be non-negative, got %zd", threads);
    PyObject *const stream = stream_wrapped_(type, NULL, stream_free_cpu_);
    if (stream) ((Stream *)stream)->threads = threads ? (sz_size_t)threads : sz_parallel_concurrency();
    return stream;
}

static PyObject *Stream_cuda(PyObject *type, PyObject *ordinal) {
    return stream_created_(type, sz_stream_init_cuda, sz_stream_free_cuda, ordinal, "Stream.cuda()");
}

static PyObject *Stream_rocm(PyObject *type, PyObject *ordinal) {
    return stream_created_(type, sz_stream_init_rocm, sz_stream_free_rocm, ordinal, "Stream.rocm()");
}

static PyObject *Stream_metal(PyObject *type, PyObject *ordinal) {
    return stream_created_(type, sz_stream_init_metal, sz_stream_free_metal, ordinal, "Stream.metal()");
}

static PyObject *Stream_adopt_cuda(PyObject *type, PyObject *const *args, Py_ssize_t args_count) {
    return stream_adopted_(type, sz_stream_adopt_cuda, sz_stream_free_cuda, args, args_count, "Stream.adopt_cuda()");
}

static PyObject *Stream_adopt_rocm(PyObject *type, PyObject *const *args, Py_ssize_t args_count) {
    return stream_adopted_(type, sz_stream_adopt_rocm, sz_stream_free_rocm, args, args_count, "Stream.adopt_rocm()");
}

static PyObject *Stream_adopt_metal(PyObject *type, PyObject *const *args, Py_ssize_t args_count) {
    return stream_adopted_(type, sz_stream_adopt_metal, sz_stream_free_metal, args, args_count, "Stream.adopt_metal()");
}

static void Stream_dealloc(Stream *self) {
    Py_BEGIN_ALLOW_THREADS;
    self->free(self->handle);
    Py_END_ALLOW_THREADS;
    sz_py_free_(self);
}

static PyMethodDef Stream_methods[] = {
    {"cpu", (PyCFunction)Stream_cpu, METH_CLASS | METH_FASTCALL, doc_Stream_cpu},
    {"cuda", Stream_cuda, METH_CLASS | METH_O, doc_Stream_open},
    {"rocm", Stream_rocm, METH_CLASS | METH_O, doc_Stream_open},
    {"metal", Stream_metal, METH_CLASS | METH_O, doc_Stream_open},
    {"adopt_cuda", (PyCFunction)Stream_adopt_cuda, METH_CLASS | METH_FASTCALL, doc_Stream_adopt},
    {"adopt_rocm", (PyCFunction)Stream_adopt_rocm, METH_CLASS | METH_FASTCALL, doc_Stream_adopt},
    {"adopt_metal", (PyCFunction)Stream_adopt_metal, METH_CLASS | METH_FASTCALL, doc_Stream_adopt},
    {NULL, NULL, 0, NULL},
};

static PyType_Slot StreamType_slots[] = {
    {Py_tp_doc, (void *)doc_Stream},
    {Py_tp_methods, Stream_methods},
    {Py_tp_dealloc, (void *)Stream_dealloc},
    {0, NULL},
};

static PyType_Spec StreamType_spec = {
    .name = "stringzilla.Stream",
    .basicsize = sizeof(Stream),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = StreamType_slots,
};

/** Bytes in unified, device or pinned memory of one capability group, made by @c memory_copy, freed
 *  by @c allocator on @c stream. */
typedef struct {
    PyObject ob_base;

    /** The first byte, or null when empty. */
    sz_ptr_t data;
    sz_size_t length;
    sz_allocator_t allocator;

    /** CUDA or ROCm device memory, which the host cannot read or write; Metal shares its blocks. */
    sz_bool_t device_only;
} Buffer;

static void Buffer_dealloc(Buffer *self) {
    // A null stream frees on the block's own device, so a buffer may outlive its making stream.
    if (self->data) {
        PyThreadState *const released = sz_py_free_begin_(&self->allocator);
        self->allocator.free(self->data, self->length, self->allocator.handle, NULL);
        sz_py_free_end_(released);
    }
    sz_py_free_(self);
}

static int Buffer_getbuffer(Buffer *self, Py_buffer *view, int flags) {
    if (self->device_only) {
        view->obj = NULL;
        PyErr_SetString(PyExc_BufferError, "a device Buffer is no host memory; copy it into a pinned one first");
        return -1;
    }
    return PyBuffer_FillInfo(view, (PyObject *)self, self->data, (Py_ssize_t)self->length, 0, flags);
}

static char const doc_Buffer[] =                                                                       //
    "Writable bytes in unified, device or pinned memory of one capability group, which only\n"         //
    "`memory_copy` makes.\n\n"                                                                         //
    "Engines of those capabilities read and write it in place. The host reads and writes a unified\n"  //
    "or pinned one through `memoryview`, cast to the shape a verb takes, while a device one on CUDA\n" //
    "or ROCm refuses the buffer protocol. The block is freed with the object and may outlive its\n"    //
    "stream.\n\n"                                                                                      //
    "Example:\n"                                                                                       //
    "    >>> distances = sz.memory_copy(bytearray(16), sz.capabilities_enabled_cpu)\n"                 //
    "    >>> memoryview(distances).cast('Q', (1, 2)).tolist()\n"                                       //
    "    [[0, 0]]";

static PyTypeObject *BufferType;

static PyType_Slot BufferType_slots[] = {
    {Py_tp_doc, (void *)doc_Buffer},
    {Py_tp_dealloc, (void *)Buffer_dealloc},
    {Py_bf_getbuffer, (void *)Buffer_getbuffer},
    {0, NULL},
};

static PyType_Spec BufferType_spec = {
    .name = "stringzilla.Buffer",
    .basicsize = sizeof(Buffer),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = BufferType_slots,
};

static char const doc_memory_copy[] =                                                                     //
    "Copy any buffer into a new block of one memory of `capabilities`, in C order, or into `out`.\n\n"    //
    "Only a verb given no `workspace=` allocates, device scratch for that call alone, so this is where\n" //
    "memory a GPU engine reads or writes comes from. Every kind is the host heap for CPU capabilities;\n" //
    "on a GPU, `UNIFIED` is migrating pages on CUDA and ROCm and a shared buffer on Metal, `DEVICE` is\n" //
    "memory only the device reaches, for workspaces, and `PINNED` is page-locked host memory, for\n"      //
    "results the host reads.\n\n"                                                                         //
    "Args:\n"                                                                                             //
    "    buffer (Buffer | int): Any object exporting the buffer protocol, like bytes or a NumPy\n"        //
    "        array, a device `Buffer`, or a byte count for a new block, zeroed unless only the\n"         //
    "        device reaches it.\n"                                                                        //
    "    capabilities (Capability): A producer's mask, which names the vendor.\n"                         //
    "    memory (MemoryKind, optional): `PINNED`, the default, `DEVICE` or `UNIFIED`.\n"                  //
    "    out (Buffer, optional): An existing block of at least the source's bytes to copy into,\n"        //
    "        copied on `stream` and returned instead of a new one; `memory` then has no effect.\n"        //
    "    stream (Stream, optional): A stream of that vendor, naming the device the block\n"               //
    "        is made on and the copy queues on, or None on the CPU.\n\n"                                  //
    "Returns:\n"                                                                                          //
    "    Buffer: The bytes of `buffer`, writable, owning their block, or `out`, with the copy\n"          //
    "    complete: a copy on a GPU stream joins that stream before returning.\n\n"                        //
    "Raises:\n"                                                                                           //
    "    TypeError: A `buffer` exporting no buffer protocol, a `memory` that is no `MemoryKind`, an\n"    //
    "        `out` that is no `Buffer`, or a byte count with an `out`.\n"                                 //
    "    ValueError: An `out` shorter than the source, a strided source a device block cannot take,\n"    //
    "        overlapping GPU copy buffers, a CUDA or ROCm device block as the source or `out` of a\n"     //
    "        copy on CPU capabilities, or a new `DEVICE` block of a GPU without a stream.\n"              //
    "    BufferError: A block the stream's device cannot reach, or a stream on CPU capabilities.\n"       //
    "    RuntimeError: This build lacks the vendor, its device does not answer, or a GPU copy has\n"      //
    "        no stream.\n"                                                                                //
    "    MemoryError: The block could not be allocated.\n\n"                                              //
    "Example:\n"                                                                                          //
    "    >>> bytes(sz.memory_copy(b'kitten', sz.capabilities_enabled_cpu))\n"                             //
    "    b'kitten'\n\n"                                                                                   //
    "Signature:\n"                                                                                        //
    "    >>> def memory_copy(buffer, capabilities, *, memory=sz.MemoryKind.PINNED, out=None,\n"           //
    "    ...                 stream=None) -> sz.Buffer: ...";

/** Copies @p bytes from @p source, or from the strided @p view when it is not C-contiguous, into
 *  @p target on @p stream, returning once the copy completes. */
static int sz_py_copy_into_(Buffer *target, void const *source, Py_buffer *view, sz_size_t bytes,
                            sz_capability_t capabilities, sz_stream_t stream) {
    sz_status_t status;
    if (view && !PyBuffer_IsContiguous(view, 'C')) {
        if (target->device_only) {
            PyErr_SetString(PyExc_ValueError, "memory_copy() into a device block takes a C-contiguous source");
            return -1;
        }
        // The host gathers a strided source itself, so the stream's work on the block ends first
        Py_BEGIN_ALLOW_THREADS;
        status = sz_stream_synchronize_best(capabilities, stream);
        Py_END_ALLOW_THREADS;
        if (status == sz_success_k) return bytes ? PyBuffer_ToContiguous(target->data, view, view->len, 'C') : 0;
        sz_py_raise_status(status, "memory_copy()");
        return -1;
    }
    if (bytes && stream) {
        sz_size_t const from = (sz_size_t)source, to = (sz_size_t)target->data;
        if ((from >= to ? from - to : to - from) < bytes) {
            PyErr_SetString(PyExc_ValueError, "memory_copy() on a GPU requires disjoint source and out buffers");
            return -1;
        }
    }
    Py_BEGIN_ALLOW_THREADS;
    if (stream) status = sz_memory_copy_best(target->data, source, bytes, capabilities, stream);
    else {
        if (bytes) memmove(target->data, source, bytes);
        status = sz_success_k;
    }
    // The caller releases the source export next, so the transfer must finish reading it first
    if (status == sz_success_k && stream) status = sz_stream_synchronize_best(capabilities, stream);
    Py_END_ALLOW_THREADS;
    if (status == sz_success_k) return 0;
    sz_py_raise_status(status, "memory_copy()");
    return -1;
}

static PyObject *module_memory_copy(PyObject *unused_module, PyObject *const *args, Py_ssize_t positional_args_count,
                                    PyObject *args_names_tuple) {
    sz_unused_(unused_module);
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "memory_copy() takes at most 2 positional arguments, got %zd",
                     positional_args_count);
        return NULL;
    }
    PyObject *buffer_object = positional_args_count > 0 ? args[0] : NULL;
    PyObject *capabilities_object = positional_args_count > 1 ? args[1] : NULL;
    PyObject *memory_object = NULL, *out_object = NULL, *stream_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject **slot = PyUnicode_CompareWithASCIIString(key, "buffer") == 0         ? &buffer_object
                          : PyUnicode_CompareWithASCIIString(key, "capabilities") == 0 ? &capabilities_object
                          : PyUnicode_CompareWithASCIIString(key, "memory") == 0       ? &memory_object
                          : PyUnicode_CompareWithASCIIString(key, "out") == 0          ? &out_object
                          : PyUnicode_CompareWithASCIIString(key, "stream") == 0       ? &stream_object
                                                                                       : NULL;
        if (!slot) return PyErr_Format(PyExc_TypeError, "memory_copy() got an unexpected keyword argument '%U'", key);
        if (*slot) return PyErr_Format(PyExc_TypeError, "memory_copy() got multiple values for argument '%U'", key);
        *slot = args[positional_args_count + keyword_index];
    }
    if (!buffer_object || !capabilities_object) {
        PyErr_Format(PyExc_TypeError, "memory_copy() missing required argument '%s'",
                     buffer_object ? "capabilities" : "buffer");
        return NULL;
    }
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    sz_capability_t const capabilities = (sz_capability_t)bits;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;

    Buffer *out = NULL;
    if (out_object && out_object != Py_None) {
        if (!PyObject_TypeCheck(out_object, BufferType))
            return PyErr_Format(PyExc_TypeError, "memory_copy() out must be a Buffer");
        out = (Buffer *)out_object;
    }

    sz_py_allocator_init_t const init = sz_py_export_memory_kind(memory_object);
    if (!init) return NULL;

    Buffer const *const source_buffer = PyObject_TypeCheck(buffer_object, BufferType) ? (Buffer const *)buffer_object
                                                                                      : NULL;
    int const source_device_only = source_buffer && source_buffer->device_only;
    // A copy on the CPU is a host `memcpy`, which would read or write a device pointer
    if (capabilities < sz_cap_cuda_k && (source_device_only || (out && out->device_only)))
        return PyErr_Format(PyExc_ValueError, "memory_copy() on CPU capabilities cannot reach a device Buffer");
    if (capabilities < sz_cap_cuda_k && stream) {
        sz_py_raise_status(sz_device_memory_mismatch_k, "memory_copy() with a stream on CPU capabilities");
        return NULL;
    }
    if (capabilities >= sz_cap_cuda_k && !stream && !out && init == sz_allocator_init_device_best)
        return PyErr_Format(PyExc_ValueError, "memory_copy() needs a stream to name the device of a `DEVICE` block");
    // Only a new host-visible block from a byte count needs no stream on a GPU
    if (capabilities >= sz_cap_cuda_k && !stream && (out || !PyLong_Check(buffer_object))) {
        sz_py_raise_status(sz_missing_gpu_k, "memory_copy() without a stream");
        return NULL;
    }
    // Other vendors' runtimes cannot reach these device blocks, and Metal reads them as host memory
    if (source_device_only || (out && out->device_only)) {
        sz_allocator_t device;
        if (sz_allocator_init_device_best(&device, capabilities) != sz_success_k ||
            (source_device_only && source_buffer->allocator.allocate != device.allocate) ||
            (out && out->device_only && out->allocator.allocate != device.allocate)) {
            sz_py_raise_status(sz_device_memory_mismatch_k, "memory_copy() with a foreign device Buffer");
            return NULL;
        }
    }

    Py_buffer source;
    Py_buffer *view = NULL;
    void const *source_data = NULL;
    sz_size_t bytes = 0;
    if (PyLong_Check(buffer_object)) {
        if (out) return PyErr_Format(PyExc_TypeError, "memory_copy() takes a byte count only for a new block");
        bytes = PyLong_AsSize_t(buffer_object);
        if (bytes == (sz_size_t)-1 && PyErr_Occurred()) return NULL;
    }
    else if (source_device_only) source_data = source_buffer->data, bytes = source_buffer->length;
    else {
        if (PyObject_GetBuffer(buffer_object, &source, PyBUF_FULL_RO) != 0) return NULL;
        view = &source, source_data = source.buf, bytes = (sz_size_t)source.len;
    }

    if (out) {
        int failed = 0;
        if (out->length < bytes) {
            PyErr_Format(PyExc_ValueError, "memory_copy() out holds %zu bytes, the source %zu", (size_t)out->length,
                         (size_t)bytes);
            failed = 1;
        }
        // A strided source may alias `out`, so it is packed before any byte of `out` changes
        else if (bytes && view && !out->device_only && !PyBuffer_IsContiguous(view, 'C')) {
            sz_status_t joined;
            Py_BEGIN_ALLOW_THREADS;
            joined = sz_stream_synchronize_best(capabilities, stream);
            Py_END_ALLOW_THREADS;
            if (joined != sz_success_k) sz_py_raise_status(joined, "memory_copy()");
            failed = joined != sz_success_k;
            if (!failed) {
                PyObject *const packed = PyBytes_FromStringAndSize(NULL, view->len);
                if (!packed) failed = 1;
                else {
                    char *const packed_data = PyBytes_AsString(packed);
                    failed = PyBuffer_ToContiguous(packed_data, view, view->len, 'C');
                    if (!failed) memcpy(out->data, packed_data, bytes);
                    Py_DECREF(packed);
                }
            }
        }
        else failed = sz_py_copy_into_(out, source_data, view, bytes, capabilities, stream);
        if (view) PyBuffer_Release(view);
        if (failed) return NULL;
        Py_INCREF(out_object);
        return out_object;
    }

    Buffer *result = PyObject_New(Buffer, BufferType);
    if (!result) {
        if (view) PyBuffer_Release(view);
        return NULL;
    }
    result->data = NULL, result->length = bytes;
    // Metal shares its device blocks with the host, so only CUDA and ROCm ones are device-only
    result->device_only = (sz_bool_t)(init == sz_allocator_init_device_best && capabilities >= sz_cap_cuda_k &&
                                      capabilities < sz_cap_metal_k);
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = init(&result->allocator, capabilities);
    if (status == sz_success_k && result->length) {
        result->data = (sz_ptr_t)result->allocator.allocate(result->length, result->allocator.handle, stream);
        if (!result->data) status = sz_bad_alloc_k;
    }
    Py_END_ALLOW_THREADS;
    int failed = status != sz_success_k;
    if (failed) sz_py_raise_status(status, "memory_copy()");
    else if (!PyLong_Check(buffer_object))
        failed = sz_py_copy_into_(result, source_data, view, bytes, capabilities, stream);
    else if (result->data && !result->device_only) memset(result->data, 0, result->length);
    if (view) PyBuffer_Release(view);
    if (failed) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject *)result;
}

/** Builds the @c stringzilla enum @p name over the @p base of Python's @c enum module, stealing
 *  @p members, or returns @c NULL. */
static PyObject *enum_type_new_(char const *base, char const *name, PyObject *members) {
    PyObject *enum_module = members ? PyImport_ImportModule("enum") : NULL;
    PyObject *enum_base = enum_module ? PyObject_GetAttrString(enum_module, base) : NULL;
    PyObject *enum_name = enum_base ? PyUnicode_FromString(name) : NULL;
    PyObject *enum_args = enum_name ? PyTuple_Pack(2, enum_name, members) : NULL;
    // Without `module`, the enum takes the import machinery's module name and cannot unpickle
    PyObject *module_name = enum_args ? PyUnicode_FromString("stringzilla") : NULL;
    PyObject *enum_kwargs = module_name ? PyDict_New() : NULL;
    if (enum_kwargs && PyDict_SetItemString(enum_kwargs, "module", module_name) < 0) Py_CLEAR(enum_kwargs);
    PyObject *type = enum_kwargs ? PyObject_Call(enum_base, enum_args, enum_kwargs) : NULL;
    Py_XDECREF(enum_kwargs);
    Py_XDECREF(module_name);
    Py_XDECREF(enum_args);
    Py_XDECREF(enum_name);
    Py_XDECREF(enum_base);
    Py_XDECREF(enum_module);
    Py_XDECREF(members);
    return type;
}

/** Builds the @c Capability IntFlag with one member per CPU capability, each spelled as the C
 *  library spells it, or returns @c NULL. */
static PyObject *capability_type_new_(void) {
    PyObject *members = PyDict_New();
    for (unsigned bit = 0; members && bit != 64; ++bit) {
        sz_capability_t const flag = (sz_capability_t)1 << bit;
        char name[STRINGZILLA_CAPABILITIES_NAME_CAPACITY];
        if ((flag & sz_cap_gpus_k) || !sz_capabilities_name(flag, name, sizeof(name))) continue;
        for (char *letter = name; *letter; ++letter) *letter = (char)toupper((unsigned char)*letter);
        PyObject *value = PyLong_FromUnsignedLongLong(flag);
        if (!value || PyDict_SetItemString(members, name, value) < 0) Py_CLEAR(members);
        Py_XDECREF(value);
    }
    return enum_type_new_("IntFlag", "Capability", members);
}

/** Builds the @c MemoryKind IntEnum, each member an index into @c memory_kind_allocators, or
 *  returns @c NULL. */
static PyObject *memory_kind_type_new_(void) {
    PyObject *members = PyDict_New();
    for (long kind = 0; members && kind != memory_kinds_count_k; ++kind) {
        PyObject *value = PyLong_FromLong(kind);
        if (!value || PyDict_SetItemString(members, memory_kind_names[kind], value) < 0) Py_CLEAR(members);
        Py_XDECREF(value);
    }
    return enum_type_new_("IntEnum", "MemoryKind", members);
}

#pragma endregion Capabilities

static void stringzilla_cleanup(PyObject *m) {
    // Drain both free-lists, releasing the headers parked for reuse during the interpreter's lifetime.
    stringzilla_state_t *state = (stringzilla_state_t *)PyModule_GetState(m);
    if (!state) return;
    for (String *node = state->string_freelist_head; node;) {
        String *next = (String *)node->parent;
        PyObject_Free(node);
        node = next;
    }
    for (Strings *node = state->strings_freelist_head; node;) {
        Strings *next = (Strings *)node->parent;
        PyObject_Free(node);
        node = next;
    }
    state->string_freelist_head = NULL;
    state->string_freelist_count = 0;
    state->strings_freelist_head = NULL;
    state->strings_freelist_count = 0;
}

#pragma region Engine Arguments

PyObject *MissingKernelErrorType = NULL;

char const doc_MissingKernelError[] =                                                            //
    "Raised when no kernel serves the call under the capabilities it may use.\n"                 //
    "\n"                                                                                         //
    "A build without multiversioning keeps only its best kernel for each entry, so a narrower\n" //
    "mask may find none.\n"                                                                      //
    "Derives from `LookupError`, as the kernel lookup came back empty.\n"                        //
    "\n"                                                                                         //
    "Example:\n"                                                                                 //
    "  >>> issubclass(sz.MissingKernelError, LookupError)\n"                                     //
    "  True";

void sz_py_raise_status(sz_status_t status, char const *context) {
    switch (status) {
    case sz_bad_alloc_k: PyErr_Format(PyExc_MemoryError, "%s: could not allocate", context); break;
    case sz_invalid_utf8_k: PyErr_Format(PyExc_ValueError, "%s: input is not well-formed UTF-8", context); break;
    case sz_contains_duplicates_k: PyErr_Format(PyExc_ValueError, "%s: input repeats an entry", context); break;
    case sz_overflow_risk_k: PyErr_Format(PyExc_OverflowError, "%s: input outgrows the index width", context); break;
    case sz_unexpected_dimensions_k: PyErr_Format(PyExc_ValueError, "%s: arguments disagree on shape", context); break;
    case sz_missing_gpu_k: PyErr_Format(PyExc_RuntimeError, "%s: no GPU device answers here", context); break;
    case sz_device_code_mismatch_k:
        PyErr_Format(PyExc_RuntimeError, "%s: the engine lives on another device, or the device refused the work",
                     context);
        break;
    case sz_device_memory_mismatch_k:
        PyErr_Format(PyExc_BufferError, "%s: memory the device cannot reach", context);
        break;
    case sz_missing_kernel_k:
        PyErr_Format(MissingKernelErrorType, "%s: no kernel for these capabilities", context);
        break;
    case sz_misaligned_k:
        PyErr_Format(PyExc_ValueError, "%s: a workspace part is off the %d-byte alignment", context,
                     (int)sz_default_alignment_k);
        break;
    case sz_missing_library_k: PyErr_Format(PyExc_RuntimeError, "%s: no StringZilla library is linked", context); break;
    case sz_unsupported_k:
        PyErr_Format(PyExc_NotImplementedError, "%s: the build leaves out this kernel's family", context);
        break;
    default: PyErr_Format(PyExc_RuntimeError, "%s: failed with status %d", context, (int)status); break;
    }
}

int sz_py_export_strings(PyObject *object, char const *name, sz_strings_view_t *strings) {
    if (sz_py_export_strings_as_view(object, strings)) return 0;
    PyObject *type_name = sz_py_type_name_(Py_TYPE(object));
    PyErr_Format(PyExc_TypeError, "%s must be a stringzilla.Strings, got %V", name, type_name, "?");
    Py_XDECREF(type_name);
    return -1;
}

int sz_py_export_stream(PyObject *stream_object, sz_stream_t *stream) {
    int const absent = !stream_object || stream_object == Py_None;
    if (!absent && !PyObject_TypeCheck(stream_object, StreamType)) {
        PyErr_SetString(PyExc_TypeError, "stream must be a Stream or None");
        return -1;
    }
    *stream = absent ? NULL : ((Stream *)stream_object)->handle;
    return 0;
}

int sz_py_export_parallel_stream(PyObject *stream_object, sz_capability_t capability, sz_stream_or_threads_t *stream) {
    if (sz_py_export_stream(stream_object, &stream->handle) != 0) return -1;
    int const absent = !stream_object || stream_object == Py_None, on_gpu = capability >= sz_cap_cuda_k;
    if (!absent && on_gpu != (stream->handle != NULL)) {
        PyErr_SetString(PyExc_BufferError,
                        on_gpu ? "a CPU stream can't run a call on a GPU" : "a GPU stream can't run a call on the CPU");
        return -1;
    }
    stream->threads = absent ? 1 : ((Stream *)stream_object)->threads;
    return 0;
}

int sz_py_export_output_buffer(PyObject *object, char const *name, Py_ssize_t itemsize, int rank,
                               sz_size_t const *extents, Py_buffer *view, sz_size_t *strides) {
    if (PyObject_GetBuffer(object, view, PyBUF_STRIDES | PyBUF_WRITABLE) != 0) return -1;
    if (view->ndim != rank) {
        PyErr_Format(PyExc_ValueError, "%s must be a %d-dimensional buffer, got %d", name, rank, view->ndim);
        PyBuffer_Release(view);
        return -1;
    }
    if (view->itemsize != itemsize) {
        PyErr_Format(PyExc_TypeError, "%s must hold %zd-byte items, got %zd-byte ones", name, itemsize, view->itemsize);
        PyBuffer_Release(view);
        return -1;
    }
    for (int axis = 0; axis != rank; ++axis) {
        if ((sz_size_t)view->shape[axis] < extents[axis]) {
            PyErr_Format(PyExc_ValueError, "%s axis %d holds %zd entries, need %zu", name, axis, view->shape[axis],
                         extents[axis]);
            PyBuffer_Release(view);
            return -1;
        }
        // A stride the verb cannot express: it counts bytes forward, never backwards.
        if (view->strides[axis] < itemsize) {
            PyErr_Format(PyExc_ValueError, "%s axis %d must step forward", name, axis);
            PyBuffer_Release(view);
            return -1;
        }
        strides[axis] = (sz_size_t)view->strides[axis];
    }
    return 0;
}

int sz_py_export_contiguous_buffer(PyObject *object, char const *name, int request, Py_ssize_t itemsize,
                                   sz_size_t count, Py_buffer *view) {
    if (PyObject_GetBuffer(object, view, request) != 0) return -1;
    if (view->itemsize != itemsize) {
        PyErr_Format(PyExc_TypeError, "%s must hold %zd-byte items, got %zd-byte ones", name, itemsize, view->itemsize);
        PyBuffer_Release(view);
        return -1;
    }
    if ((sz_size_t)(view->len / view->itemsize) < count) {
        PyErr_Format(PyExc_ValueError, "%s holds %zd entries, need %zu", name, (Py_ssize_t)(view->len / itemsize),
                     count);
        PyBuffer_Release(view);
        return -1;
    }
    return 0;
}

sz_size_t sz_py_workspace_span(sz_size_t bytes) {
    if (!bytes) return 0;
    if (bytes > STRINGZILLA_SIZE_MAX - 2 * (sz_default_alignment_k - 1)) return STRINGZILLA_SIZE_MAX;
    return sz_size_divide_round_up(bytes, sz_default_alignment_k) * sz_default_alignment_k + sz_default_alignment_k - 1;
}

/** The <tt>stringzilla.WorkspaceShape</tt> named tuple of @c sz_workspace_shape_t fields, which
 *  the module builds at import. */
static PyTypeObject *WorkspaceShapeType = NULL;

/** The <tt>stringzilla.Workspace</tt> named tuple of @c sz_workspace_t parts, built at import. */
static PyTypeObject *WorkspaceType = NULL;

static PyStructSequence_Field workspace_shape_fields[] = {
    {"fastest_bytes", "The default to allocate, 0 when the call never takes this block."},
    {"smallest_bytes", "The least accepted, 0 when a slower path runs without it."},
    {"bytes_per_slot", "Bytes per additional unit of concurrent work, or 0 for fixed sizes."},
    {NULL, NULL},
};

static PyStructSequence_Desc workspace_shape_description = {
    "stringzilla.WorkspaceShape",
    "The sizes one block of scratch accepts: `smallest_bytes`, any size from `fastest_bytes` up,\n" //
    "and, when `bytes_per_slot` is not 0, every size between them. Both sizes already hold the\n"   //
    "alignment slack of a buffer starting anywhere.",
    workspace_shape_fields,
    3,
};

static PyStructSequence_Field workspace_fields[] = {
    {"host", "Pages the calling thread reads and writes without waiting for the stream."},
    {"device", "Memory where the stream computes: host pages on the CPU, device memory on a GPU."},
    {NULL, NULL},
};

static PyStructSequence_Desc workspace_description = {
    "stringzilla.Workspace",
    "The scratch a call can use, one `WorkspaceShape` per side of its stream.",
    workspace_fields,
    2,
};

static PyObject *sz_py_workspace_shape_from_record_(sz_workspace_shape_t const *record) {
    sz_size_t const fields[3] = {sz_py_workspace_span(record->fastest_bytes),
                                 sz_py_workspace_span(record->smallest_bytes), record->bytes_per_slot};
    PyObject *shape = PyStructSequence_New(WorkspaceShapeType);
    for (Py_ssize_t index = 0; shape && index != 3; ++index) {
        PyObject *const size = PyLong_FromSize_t(fields[index]);
        if (size) PyStructSequence_SetItem(shape, index, size);
        else Py_CLEAR(shape);
    }
    return shape;
}

PyObject *sz_py_workspace_from_record(sz_workspace_t const *record) {
    sz_workspace_shape_t const *const parts[2] = {&record->host, &record->device};
    PyObject *workspace = PyStructSequence_New(WorkspaceType);
    for (Py_ssize_t index = 0; workspace && index != 2; ++index) {
        PyObject *const shape = sz_py_workspace_shape_from_record_(parts[index]);
        if (shape) PyStructSequence_SetItem(workspace, index, shape);
        else Py_CLEAR(workspace);
    }
    return workspace;
}

int sz_py_workspace_open(sz_py_workspace_t *workspace, PyObject *object, sz_size_t needed, sz_capability_t capability) {
    workspace->view.obj = NULL, workspace->data = workspace->allocated = NULL, workspace->bytes = 0;
    workspace->given = (sz_bool_t)(object && object != Py_None);
    if (!workspace->given) return 1;
    // GPU scratch is device memory refusing the buffer protocol, so the Buffer gives its bounds
    if (capability > sz_cap_cpus_k) {
        sz_allocator_t device_reaching;
        Buffer const *buffer = PyObject_TypeCheck(object, BufferType) ? (Buffer const *)object : NULL;
        if (!buffer || sz_allocator_init_device_best(&device_reaching, capability) != sz_success_k ||
            buffer->allocator.allocate != device_reaching.allocate) {
            PyErr_SetString(PyExc_ValueError,
                            "workspace on a GPU must be a memory_copy(..., memory=MemoryKind.DEVICE) buffer");
            return 0;
        }
        workspace->data = buffer->data, workspace->bytes = buffer->length;
        if (workspace->bytes >= needed) return 1;
        PyErr_Format(PyExc_ValueError, "workspace needs at least %zu bytes, got %zu", (size_t)needed,
                     (size_t)workspace->bytes);
        workspace->data = NULL, workspace->bytes = 0;
        return 0;
    }
    if (PyObject_GetBuffer(object, &workspace->view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
        workspace->view.obj = NULL;
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "workspace must be a writable contiguous buffer");
        return 0;
    }
    workspace->data = workspace->view.buf, workspace->bytes = (sz_size_t)workspace->view.len;
    if (workspace->bytes >= needed) return 1;
    PyErr_Format(PyExc_ValueError, "workspace needs at least %zu bytes, got %zu", (size_t)needed,
                 (size_t)workspace->bytes);
    sz_py_workspace_close(workspace);
    return 0;
}

sz_status_t sz_py_workspace_begin(sz_py_workspace_t *workspace, sz_size_t bytes, sz_capability_t capability,
                                  sz_stream_t stream) {
    if (!bytes) {
        workspace->data = NULL, workspace->bytes = 0;
        return sz_success_k;
    }
    // A zero-byte `workspace=` has a null block too, yet is the caller's, never one to allocate
    if (!workspace->given) {
        // A device block allocates on its stream's device; verbs refuse a null stream anyway
        if (capability >= sz_cap_cuda_k && !stream) return sz_missing_gpu_k;
        sz_status_t const status = sz_allocator_init_device_best(&workspace->allocator, capability);
        if (status != sz_success_k) return status;
        workspace->allocated = workspace->allocator.allocate(bytes, workspace->allocator.handle, stream);
        if (!workspace->allocated) return sz_bad_alloc_k;
        workspace->data = workspace->allocated, workspace->bytes = bytes;
        return sz_success_k;
    }
    sz_size_t const padding = (sz_default_alignment_k - (sz_size_t)workspace->data % sz_default_alignment_k) %
                              sz_default_alignment_k;
    sz_size_t const usable = workspace->bytes > padding ? workspace->bytes - padding : 0;
    workspace->data = (sz_ptr_t)workspace->data + padding, workspace->bytes = usable;
    return sz_success_k;
}

void sz_py_workspace_end(sz_py_workspace_t *workspace, sz_stream_t stream) {
    // Safe after a verb that only enqueued work: the device free queues behind it on this stream
    if (workspace->allocated)
        workspace->allocator.free(workspace->allocated, workspace->bytes, workspace->allocator.handle, stream);
    workspace->allocated = NULL;
}

void sz_py_workspace_close(sz_py_workspace_t *workspace) { PyBuffer_Release(&workspace->view); }

#pragma endregion Engine Arguments

static PyMethodDef stringzilla_methods[] = {
    // Basic `str`, `bytes`, and `bytearray`-like functionality
    {"contains", (PyCFunction)String_like_contains, STRINGZILLA_METHOD_FLAGS, doc_contains},
    {"count", (PyCFunction)String_like_count, STRINGZILLA_METHOD_FLAGS, doc_count},
    {"splitlines", (PyCFunction)String_like_splitlines, STRINGZILLA_METHOD_FLAGS, doc_splitlines},
    {"starts_with", (PyCFunction)String_like_starts_with, STRINGZILLA_METHOD_FLAGS, doc_starts_with},
    {"ends_with", (PyCFunction)String_like_ends_with, STRINGZILLA_METHOD_FLAGS, doc_ends_with},
    {"decode", (PyCFunction)String_like_decode, STRINGZILLA_METHOD_FLAGS, doc_decode},
    {"equal", (PyCFunction)String_like_equal, STRINGZILLA_METHOD_FLAGS, doc_like_equal},
    {"lstrip", (PyCFunction)String_like_lstrip, STRINGZILLA_METHOD_FLAGS, doc_lstrip},
    {"rstrip", (PyCFunction)String_like_rstrip, STRINGZILLA_METHOD_FLAGS, doc_rstrip},
    {"strip", (PyCFunction)String_like_strip, STRINGZILLA_METHOD_FLAGS, doc_strip},

    // Bidirectional operations
    {"find", (PyCFunction)String_like_find, STRINGZILLA_METHOD_FLAGS, doc_find},
    {"index", (PyCFunction)String_like_index, STRINGZILLA_METHOD_FLAGS, doc_index},
    {"partition", (PyCFunction)String_like_partition, STRINGZILLA_METHOD_FLAGS, doc_partition},
    {"split", (PyCFunction)String_like_split, STRINGZILLA_METHOD_FLAGS, doc_split},
    {"rfind", (PyCFunction)String_like_rfind, STRINGZILLA_METHOD_FLAGS, doc_rfind},
    {"rindex", (PyCFunction)String_like_rindex, STRINGZILLA_METHOD_FLAGS, doc_rindex},
    {"rpartition", (PyCFunction)String_like_rpartition, STRINGZILLA_METHOD_FLAGS, doc_rpartition},
    {"rsplit", (PyCFunction)String_like_rsplit, STRINGZILLA_METHOD_FLAGS, doc_rsplit},

    // Character search extensions
    {"find_byteset", (PyCFunction)String_like_find_byteset, STRINGZILLA_METHOD_FLAGS, doc_find_byteset},
    {"rfind_byteset", (PyCFunction)String_like_rfind_byteset, STRINGZILLA_METHOD_FLAGS, doc_rfind_byteset},
    {"find_not_byteset", (PyCFunction)String_like_find_not_byteset, STRINGZILLA_METHOD_FLAGS, doc_find_not_byteset},
    {"rfind_not_byteset", (PyCFunction)String_like_rfind_not_byteset, STRINGZILLA_METHOD_FLAGS, doc_rfind_not_byteset},
    {"count_byteset", (PyCFunction)String_like_count_byteset, STRINGZILLA_METHOD_FLAGS, doc_count_byteset},
    {"split_byteset", (PyCFunction)String_like_split_byteset, STRINGZILLA_METHOD_FLAGS, doc_split_byteset},
    {"rsplit_byteset", (PyCFunction)String_like_rsplit_byteset, STRINGZILLA_METHOD_FLAGS, doc_rsplit_byteset},

    // Lazily evaluated iterators
    {"split_iter", (PyCFunction)String_like_split_iterator, STRINGZILLA_METHOD_FLAGS, doc_split_iter},
    {"rsplit_iter", (PyCFunction)String_like_rsplit_iterator, STRINGZILLA_METHOD_FLAGS, doc_rsplit_iter},
    {"split_byteset_iter", (PyCFunction)String_like_split_byteset_iterator, STRINGZILLA_METHOD_FLAGS,
     doc_split_byteset_iter},
    {"rsplit_byteset_iter", (PyCFunction)String_like_rsplit_byteset_iterator, STRINGZILLA_METHOD_FLAGS,
     doc_rsplit_byteset_iter},

    // UTF-8 aware operations
    {"utf8_count", (PyCFunction)String_like_utf8_count, STRINGZILLA_METHOD_FLAGS, doc_utf8_count},
    {"utf8_split_newlines", (PyCFunction)String_like_utf8_split_newlines, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_split_newlines},
    {"utf8_newlines", (PyCFunction)String_like_utf8_newlines, STRINGZILLA_METHOD_FLAGS, doc_utf8_newlines},
    {"utf8_split_whitespaces", (PyCFunction)String_like_utf8_split_whitespaces, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_split_whitespaces},
    {"utf8_whitespaces", (PyCFunction)String_like_utf8_whitespaces, STRINGZILLA_METHOD_FLAGS, doc_utf8_whitespaces},
    {"utf8_split_delimiters", (PyCFunction)String_like_utf8_split_delimiters, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_split_delimiters},
    {"utf8_delimiters", (PyCFunction)String_like_utf8_delimiters, STRINGZILLA_METHOD_FLAGS, doc_utf8_delimiters},
    {"utf8_wordbreaks", (PyCFunction)String_like_utf8_wordbreaks, STRINGZILLA_METHOD_FLAGS, doc_utf8_wordbreaks},
    {"utf8_runes", (PyCFunction)String_like_utf8_runes, STRINGZILLA_METHOD_FLAGS, doc_utf8_runes},
    {"utf8_graphemes", (PyCFunction)String_like_utf8_graphemes, STRINGZILLA_METHOD_FLAGS, doc_utf8_graphemes},
    {"utf8_sentences", (PyCFunction)String_like_utf8_sentences, STRINGZILLA_METHOD_FLAGS, doc_utf8_sentences},
    {"utf8_linebreaks", (PyCFunction)String_like_utf8_linebreaks, STRINGZILLA_METHOD_FLAGS, doc_utf8_linebreaks},
    {"utf8_uncased_fold", (PyCFunction)String_like_utf8_uncased_fold, STRINGZILLA_METHOD_FLAGS, doc_utf8_uncased_fold},
    {"utf8_normalize", (PyCFunction)String_like_utf8_normalize, STRINGZILLA_METHOD_FLAGS, doc_utf8_normalize},
    {"utf8_find_denormalized", (PyCFunction)String_like_utf8_find_denormalized, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_find_denormalized},
    {"utf8_uncased_search", (PyCFunction)String_like_utf8_uncased_search, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_uncased_search},
    {"utf8_uncased_matches", (PyCFunction)String_like_utf8_uncased_matches, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_uncased_matches},
    {"utf8_uncased_order", (PyCFunction)String_like_utf8_uncased_order, STRINGZILLA_METHOD_FLAGS,
     doc_utf8_uncased_order},

    // Dealing with larger-than-memory datasets
    {"offset_within", (PyCFunction)String_offset_within, STRINGZILLA_METHOD_FLAGS, doc_offset_within},
    {"write_to", (PyCFunction)String_write_to, STRINGZILLA_METHOD_FLAGS, doc_write_to},

    // In-place transforms
    {"translate", (PyCFunction)String_like_translate, STRINGZILLA_METHOD_FLAGS, doc_translate},

    // Dumping columns of strings
    {"to_json", (PyCFunction)module_to_json, STRINGZILLA_METHOD_FLAGS, doc_to_json},
    {"to_csv", (PyCFunction)module_to_csv, STRINGZILLA_METHOD_FLAGS, doc_to_csv},

    // Global unary extensions
    {"hash", (PyCFunction)String_like_hash, STRINGZILLA_METHOD_FLAGS, doc_like_hash},
    {"hash_multiseed", (PyCFunction)String_like_hash_multiseed, STRINGZILLA_METHOD_FLAGS, doc_hash_multiseed},
    {"bytesum", (PyCFunction)String_like_bytesum, STRINGZILLA_METHOD_FLAGS, doc_like_bytesum},
    {"sha256", (PyCFunction)String_like_sha256, STRINGZILLA_METHOD_FLAGS, doc_like_sha256},
    {"hmac_sha256", (PyCFunction)hmac_sha256, STRINGZILLA_METHOD_FLAGS, doc_hmac_sha256},
    {"fill_random", (PyCFunction)String_like_fill_random, STRINGZILLA_METHOD_FLAGS, doc_fill_random},

    // Module-level functionality
    {"random", (PyCFunction)module_random, STRINGZILLA_METHOD_FLAGS, doc_random},

    // Capability producers and the stream join
    {"configure_thread_cpu", configure_thread_cpu, METH_O, doc_configure_thread_cpu},
    {"count_devices_cuda", count_devices_cuda, METH_NOARGS, doc_count_devices_gpu},
    {"capabilities_detected_cuda", capabilities_detected_cuda, METH_O, doc_capabilities_detected_gpu},
    {"capabilities_compiled_cuda", capabilities_compiled_cuda, METH_O, doc_capabilities_compiled_gpu},
    {"capabilities_enabled_cuda", capabilities_enabled_cuda, METH_O, doc_capabilities_enabled_gpu},
    {"count_devices_rocm", count_devices_rocm, METH_NOARGS, doc_count_devices_gpu},
    {"capabilities_detected_rocm", capabilities_detected_rocm, METH_O, doc_capabilities_detected_gpu},
    {"capabilities_compiled_rocm", capabilities_compiled_rocm, METH_O, doc_capabilities_compiled_gpu},
    {"capabilities_enabled_rocm", capabilities_enabled_rocm, METH_O, doc_capabilities_enabled_gpu},
    {"count_devices_metal", count_devices_metal, METH_NOARGS, doc_count_devices_gpu},
    {"capabilities_detected_metal", capabilities_detected_metal, METH_O, doc_capabilities_detected_gpu},
    {"capabilities_compiled_metal", capabilities_compiled_metal, METH_O, doc_capabilities_compiled_gpu},
    {"capabilities_enabled_metal", capabilities_enabled_metal, METH_O, doc_capabilities_enabled_gpu},
    {"stream_synchronize", (PyCFunction)module_stream_synchronize, STRINGZILLA_METHOD_FLAGS, doc_stream_synchronize},
    {"memory_copy", (PyCFunction)module_memory_copy, STRINGZILLA_METHOD_FLAGS, doc_memory_copy},

    {NULL, NULL, 0, NULL}};

PyModuleDef stringzilla_module = {
    PyModuleDef_HEAD_INIT,
    "stringzilla",
    "Search, hash, sort, and fuzzy-match strings faster via SWAR, SIMD, and GPGPU",
    sizeof(stringzilla_state_t), // Per-interpreter free-list state; also enables `PyState_FindModule`.
    stringzilla_methods,
    NULL,
    NULL,
    NULL,
    stringzilla_cleanup,
};

/**
 *  @brief Every type the module creates, its spec, its metatype if any, and its exported name.
 *
 *  A @c NULL name means the type is created but not exported: the UTF-8 iterators are returned by
 *  methods and never constructed by name, so they need a type but no module attribute.
 */
static struct {
    char const *name;
    PyTypeObject **type;
    PyType_Spec *spec;
    PyTypeObject **metatype;
} const stringzilla_types[] = {
    {NULL, &HasherMetaType, &HasherMetaType_spec},
    {"String", &StringType, &StringType_spec},
    {"File", &FileType, &FileType_spec},
    {"Strings", &StringsType, &StringsType_spec},
    {"Stream", &StreamType, &StreamType_spec},
    {"Buffer", &BufferType, &BufferType_spec},
    {"FindSplits", &FindSplitsType, &FindSplitsType_spec},
    {"UTF8SplitNewlines", &UTF8SplitNewlinesType, &UTF8SplitNewlinesType_spec},
    {"UTF8Newlines", &UTF8NewlinesType, &UTF8NewlinesType_spec},
    {"UTF8SplitWhitespaces", &UTF8SplitWhitespacesType, &UTF8SplitWhitespacesType_spec},
    {"UTF8Whitespaces", &UTF8WhitespacesType, &UTF8WhitespacesType_spec},
    {"UTF8SplitDelimiters", &UTF8SplitDelimitersType, &UTF8SplitDelimitersType_spec},
    {"UTF8Delimiters", &UTF8DelimitersType, &UTF8DelimitersType_spec},
    {"UTF8Wordbreaks", &UTF8WordbreaksType, &UTF8WordbreaksType_spec},
    {NULL, &UTF8RunesType, &UTF8RunesType_spec},
    {NULL, &UTF8GraphemesType, &UTF8GraphemesType_spec},
    {NULL, &UTF8SentencesType, &UTF8SentencesType_spec},
    {NULL, &UTF8LinebreaksType, &UTF8LinebreaksType_spec},
    {NULL, &UTF8UncasedMatchesType, &UTF8UncasedMatchesType_spec},
    {"Hasher", &HasherType, &HasherType_spec},
    {"SHA256", &SHA256Type, &SHA256Type_spec, &HasherMetaType},
    {"SHA256Multistate", &SHA256MultistateType, &SHA256MultistateType_spec, &HasherMetaType},
    {"AES256CTRKey", &AES256CTRKeyType, &AES256CTRKeyType_spec},
    {"AES256GCMKey", &AES256GCMKeyType, &AES256GCMKeyType_spec},
    {"AES256GCMEncryptor", &AES256GCMEncryptorType, &AES256GCMEncryptorType_spec},
    {"AES256GCMDecryptor", &AES256GCMDecryptorType, &AES256GCMDecryptorType_spec},
    {"LevenshteinEngine", &LevenshteinEngineType, &LevenshteinEngineType_spec},
    {"NgramsEngine", &NgramsEngineType, &NgramsEngineType_spec},
    {"SubstringsEngine", &SubstringsEngineType, &SubstringsEngineType_spec},
    {"RegexEngine", &RegexEngineType, &RegexEngineType_spec},
    {"SubdocumentsEngine", &SubdocumentsEngineType, &SubdocumentsEngineType_spec},
};

PyMODINIT_FUNC PyInit_stringzilla(void) {
    PyObject *m;
    sz_size_t const types_count = sizeof(stringzilla_types) / sizeof(stringzilla_types[0]);

    // Created once per process, so instances made before a re-import still pass its type checks
    for (sz_size_t type_index = 0; type_index != types_count; ++type_index) {
        PyTypeObject **const type = stringzilla_types[type_index].type;
        PyTypeObject **const metatype = stringzilla_types[type_index].metatype;
        if (!*type)
            *type = (PyTypeObject *)PyType_FromMetaclass(metatype ? *metatype : NULL, NULL,
                                                         stringzilla_types[type_index].spec, NULL);
        if (!*type) return NULL;
    }

    m = PyModule_Create(&stringzilla_module);
    if (m == NULL) return NULL;

#ifdef Py_GIL_DISABLED
    // Declare that this module is safe for free-threaded Python
    PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif

    // Add version metadata
    {
        char version_str[50];
        sprintf(version_str, "%d.%d.%d", sz_version_major(), sz_version_minor(), sz_version_patch());
        PyModule_AddStringConstant(m, "__version__", version_str);
    }

    if (!WorkspaceShapeType) WorkspaceShapeType = PyStructSequence_NewType(&workspace_shape_description);
    if (!WorkspaceShapeType) goto failed;
    Py_INCREF(WorkspaceShapeType);
    if (PyModule_AddObject(m, "WorkspaceShape", (PyObject *)WorkspaceShapeType) < 0) {
        Py_DECREF(WorkspaceShapeType);
        goto failed;
    }

    if (!WorkspaceType) WorkspaceType = PyStructSequence_NewType(&workspace_description);
    if (!WorkspaceType) goto failed;
    Py_INCREF(WorkspaceType);
    if (PyModule_AddObject(m, "Workspace", (PyObject *)WorkspaceType) < 0) {
        Py_DECREF(WorkspaceType);
        goto failed;
    }

    capability_type = capability_type_new_();
    if (!capability_type) goto failed;
    Py_INCREF(capability_type);
    if (PyModule_AddObject(m, "Capability", capability_type) < 0) {
        Py_DECREF(capability_type);
        goto failed;
    }

    if (!memory_kind_type) memory_kind_type = memory_kind_type_new_();
    if (!memory_kind_type) goto failed;
    Py_INCREF(memory_kind_type);
    if (PyModule_AddObject(m, "MemoryKind", memory_kind_type) < 0) {
        Py_DECREF(memory_kind_type);
        goto failed;
    }

    // Attributes, as the library settles them once, while it loads
    struct {
        char const *name;
        sz_status_t (*query)(sz_capability_t *capabilities);
    } const masks[] = {
        {"capabilities_detected_cpu", sz_capabilities_detected_cpu},
        {"capabilities_compiled_cpu", sz_capabilities_compiled_cpu},
        {"capabilities_enabled_cpu", sz_capabilities_enabled_cpu},
    };
    for (sz_size_t mask_index = 0; mask_index != sizeof(masks) / sizeof(masks[0]); ++mask_index) {
        PyObject *mask = capabilities_read_(masks[mask_index].query, masks[mask_index].name);
        if (!mask || PyModule_AddObject(m, masks[mask_index].name, mask) < 0) {
            Py_XDECREF(mask);
            goto failed;
        }
    }

    for (sz_size_t type_index = 0; type_index != types_count; ++type_index) {
        char const *const name = stringzilla_types[type_index].name;
        if (!name) continue;
        PyTypeObject *const type = *stringzilla_types[type_index].type;
        Py_INCREF(type);
        // Only a successful `PyModule_AddObject` steals the reference, so undo just this one and let the
        // dying module release the types it already owns.
        if (PyModule_AddObject(m, name, (PyObject *)type) < 0) {
            Py_DECREF(type);
            goto failed;
        }
    }

    // A refused tag needs a class of its own, created here because a static exception object cannot
    // be built before the interpreter exists.
    AuthenticationErrorType = PyErr_NewExceptionWithDoc("stringzilla.AuthenticationError", doc_AuthenticationError,
                                                        PyExc_ValueError, NULL);
    if (!AuthenticationErrorType) goto failed;
    Py_INCREF(AuthenticationErrorType);
    if (PyModule_AddObject(m, "AuthenticationError", AuthenticationErrorType) < 0) {
        Py_DECREF(AuthenticationErrorType); // The reference the module refused to take
        Py_DECREF(AuthenticationErrorType); // The reference this translation unit holds
        AuthenticationErrorType = NULL;
        goto failed;
    }

    MissingKernelErrorType = PyErr_NewExceptionWithDoc("stringzilla.MissingKernelError", doc_MissingKernelError,
                                                       PyExc_LookupError, NULL);
    if (!MissingKernelErrorType) goto failed;
    Py_INCREF(MissingKernelErrorType);
    if (PyModule_AddObject(m, "MissingKernelError", MissingKernelErrorType) < 0) {
        Py_DECREF(MissingKernelErrorType); // The reference the module refused to take
        Py_DECREF(MissingKernelErrorType); // The reference this translation unit holds
        MissingKernelErrorType = NULL;
        goto failed;
    }

    // Export C API functions as a single capsule structure for StringZillas
    static PyAPI sz_py_api = {
        .sz_py_export_string_like = sz_py_export_string_like,
        .sz_py_export_strings_as_view = sz_py_export_strings_as_view,
        .sz_py_export_strings_as_u32tape = sz_py_export_strings_as_u32tape,
        .sz_py_export_strings_as_u64tape = sz_py_export_strings_as_u64tape,
    };
    if (PyModule_AddObject(m, "_sz_py_api", PyCapsule_New(&sz_py_api, "_sz_py_api", NULL)) < 0) goto failed;

    return m;

failed:
    Py_DECREF(m);
    return NULL;
}
