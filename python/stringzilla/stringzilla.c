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
 *  - @c sz_py_replace_strings_allocator.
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
 *  the @c sz_allocator_t that @c sz_py_replace_strings_allocator fills, four pointers with
 *  @c reallocate between @c allocate and @c free, and for the 32-byte @c sz_strings_view_t, so an
 *  importer builds against the same headers.
 */
typedef struct PyAPI {
    sz_bool_t (*sz_py_export_string_like)(PyObject *, sz_cptr_t *, sz_size_t *);
    sz_bool_t (*sz_py_export_strings_as_view)(PyObject *, sz_strings_view_t *);
    sz_bool_t (*sz_py_export_strings_as_u32tape)(PyObject *, sz_cptr_t *, sz_u32_t const **, sz_size_t *);
    sz_bool_t (*sz_py_export_strings_as_u64tape)(PyObject *, sz_cptr_t *, sz_u64_t const **, sz_size_t *);
    sz_bool_t (*sz_py_replace_strings_allocator)(PyObject *, sz_allocator_t *);
} PyAPI;

#pragma region Capabilities

/** The @c stringzilla.Capability flags class every capability query speaks, built at import. */
static PyObject *capability_type = NULL;

int sz_py_export_capabilities(PyObject *capabilities_object, sz_capability_t *capabilities) {
    if (!capabilities_object || capabilities_object == Py_None) {
        *capabilities = sz_cap_cpus_k;
        return 0;
    }
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return -1;
    // The lookup drops what this CPU lacks, and a GPU capability would get host pointers
    *capabilities = (sz_capability_t)bits & sz_cap_cpus_k;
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
    if (*capabilities >= sz_cap_cuda_k) return 0;
    if (*stream) {
        PyErr_SetString(PyExc_ValueError, "a CPU engine takes no stream");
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

/** One GPU producer's device count, raising the status of a vendor with none. */
static PyObject *devices_counted_(sz_status_t (*count_devices)(sz_size_t *), char const *context) {
    sz_size_t count = 0;
    sz_status_t const status = count_devices(&count);
    if (status == sz_success_k) return PyLong_FromSize_t(count);
    sz_py_raise_status(status, context);
    return NULL;
}

/** One GPU producer's capabilities of the device numbered @p ordinal_object. */
static PyObject *capabilities_of_ordinal_(sz_status_t (*query)(sz_size_t, sz_capability_t *), PyObject *ordinal_object,
                                          char const *context) {
    Py_ssize_t const ordinal = PyLong_AsSsize_t(ordinal_object);
    if (ordinal == -1 && PyErr_Occurred()) return NULL;
    if (ordinal < 0)
        return PyErr_Format(PyExc_ValueError, "%s: ordinal must be non-negative, got %zd", context, ordinal);
    sz_capability_t capabilities = 0;
    sz_status_t const status = query((sz_size_t)ordinal, &capabilities);
    return capabilities_reported_(status, capabilities, context);
}

/** One producer's capabilities that take no ordinal. */
static PyObject *capabilities_read_(sz_status_t (*query)(sz_capability_t *), char const *context) {
    sz_capability_t capabilities = 0;
    sz_status_t const status = query(&capabilities);
    return capabilities_reported_(status, capabilities, context);
}

/** One GPU producer's new stream on the device numbered @p ordinal_object, as an integer. */
static PyObject *stream_created_(sz_status_t (*init)(sz_size_t, sz_stream_t *), PyObject *ordinal_object,
                                 char const *context) {
    Py_ssize_t const ordinal = PyLong_AsSsize_t(ordinal_object);
    if (ordinal == -1 && PyErr_Occurred()) return NULL;
    if (ordinal < 0)
        return PyErr_Format(PyExc_ValueError, "%s: ordinal must be non-negative, got %zd", context, ordinal);
    sz_stream_t stream = NULL;
    sz_status_t const status = init((sz_size_t)ordinal, &stream);
    if (status == sz_success_k) return PyLong_FromVoidPtr(stream);
    sz_py_raise_status(status, context);
    return NULL;
}

/** Frees a stream one GPU producer made, carried as an integer. */
static PyObject *stream_freed_(sz_status_t (*release)(sz_stream_t), PyObject *stream_object, char const *context) {
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;
    sz_status_t const status = release(stream);
    if (status == sz_success_k) Py_RETURN_NONE;
    sz_py_raise_status(status, context);
    return NULL;
}

static char const doc_capabilities_detected_cpu[] =                                                  //
    "Get the capabilities this CPU can execute.\n\n"                                                 //
    "Detected from CPUID or HWCAP. Says nothing about whether the kernels were compiled in, which\n" //
    "`capabilities_compiled_cpu` reports.\n\n"                                                       //
    "Signature:\n"                                                                                   //
    "    >>> def capabilities_detected_cpu() -> sz.Capability: ...";

static PyObject *capabilities_detected_cpu(PyObject *unused_module, PyObject *unused_args) {
    sz_unused_(unused_module);
    sz_unused_(unused_args);
    return capabilities_read_(sz_capabilities_detected_cpu, "capabilities_detected_cpu()");
}

static char const doc_capabilities_compiled_cpu[] =                                                      //
    "Get the CPU capabilities whose kernels were compiled into this binary.\n\n"                         //
    "Decided at build time. Independent of the hardware: a binary built with a broken probe toolchain\n" //
    "still detects this machine's full set while containing no SIMD kernels at all, which is what\n"     //
    "makes a scalar build hard to spot.\n\n"                                                             //
    "Signature:\n"                                                                                       //
    "    >>> def capabilities_compiled_cpu() -> sz.Capability: ...";

static PyObject *capabilities_compiled_cpu(PyObject *unused_module, PyObject *unused_args) {
    sz_unused_(unused_module);
    sz_unused_(unused_args);
    return capabilities_read_(sz_capabilities_compiled_cpu, "capabilities_compiled_cpu()");
}

static char const doc_capabilities_enabled_cpu[] =                                                  //
    "Get the CPU capabilities kernels run with, unless a call passes `capabilities=`.\n\n"          //
    "It is `capabilities_detected_cpu() & capabilities_compiled_cpu()`, and always has SERIAL.\n\n" //
    "Signature:\n"                                                                                  //
    "    >>> def capabilities_enabled_cpu() -> sz.Capability: ...";

static PyObject *capabilities_enabled_cpu(PyObject *unused_module, PyObject *unused_args) {
    sz_unused_(unused_module);
    sz_unused_(unused_args);
    return capabilities_read_(sz_capabilities_enabled_cpu, "capabilities_enabled_cpu()");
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
    "Raises:\n"                                                                                      //
    "    RuntimeError: No device of that vendor answers, or this build lacks its kernels.\n\n"       //
    "Signature:\n"                                                                                   //
    "    >>> def count_devices_cuda() -> int: ...";

static char const doc_capabilities_detected_gpu[] =                                                  //
    "Get the capabilities a GPU can execute, by its runtime's ordinal, whether or not the kernels\n" //
    "were compiled in: `capabilities_detected_cuda`, and the `_rocm` and `_metal` ones alike.\n\n"   //
    "Returns:\n"                                                                                     //
    "    Capability: GPU bits sit above every member, so they print as a number.\n\n"                //
    "Raises:\n"                                                                                      //
    "    RuntimeError: No device with that ordinal answers.\n\n"                                     //
    "Signature:\n"                                                                                   //
    "    >>> def capabilities_detected_cuda(ordinal, /) -> sz.Capability: ...";

static char const doc_capabilities_compiled_gpu[] =                                                     //
    "Get the capabilities whose kernels this binary holds code for that a GPU runs, by its runtime's\n" //
    "ordinal, whether or not it offers them: `capabilities_compiled_cuda`, and the `_rocm` and\n"       //
    "`_metal` ones alike.\n\n"                                                                          //
    "Raises:\n"                                                                                         //
    "    RuntimeError: No device with that ordinal answers.\n\n"                                        //
    "Signature:\n"                                                                                      //
    "    >>> def capabilities_compiled_cuda(ordinal, /) -> sz.Capability: ...";

static char const doc_capabilities_enabled_gpu[] =                                                         //
    "Get the capabilities kernels run with on a GPU, by its runtime's ordinal, both detected and\n"        //
    "compiled: `capabilities_enabled_cuda`, and the `_rocm` and `_metal` ones alike. Engines,\n"           //
    "`Strings.copy` and `synchronize` take this mask, which names the vendor, and a stream, which names\n" //
    "the device.\n\n"                                                                                      //
    "Raises:\n"                                                                                            //
    "    RuntimeError: No device with that ordinal answers.\n\n"                                           //
    "Signature:\n"                                                                                         //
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

static char const doc_stream_init_gpu[] =                                                                  //
    "Create a stream on a GPU, by its runtime's ordinal, which names that device to the engines,\n"        //
    "`Strings.copy` and `synchronize` it is passed to: `stream_init_cuda`, and the `_rocm` and `_metal`\n" //
    "ones alike. Free it with the matching `*_stream_free` once its work is synchronized.\n\n"             //
    "Returns:\n"                                                                                           //
    "    int: The `cudaStream_t`, `hipStream_t` or `id<MTLCommandQueue>` handle.\n\n"                      //
    "Raises:\n"                                                                                            //
    "    RuntimeError: No device with that ordinal answers, or this build lacks its vendor.\n\n"           //
    "Signature:\n"                                                                                         //
    "    >>> def stream_init_cuda(ordinal, /) -> int: ...";

static char const doc_stream_free_gpu[] =                                                        //
    "Free a stream `stream_init_cuda` made, and the `_rocm` and `_metal` ones alike, once\n"     //
    "`synchronize` joined whatever was queued on it; nothing may use the stream afterwards.\n\n" //
    "Signature:\n"                                                                               //
    "    >>> def stream_free_cuda(stream, /) -> None: ...";

static PyObject *stream_init_cuda(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return stream_created_(sz_stream_init_cuda, ordinal, "stream_init_cuda()");
}

static PyObject *stream_free_cuda(PyObject *unused_module, PyObject *stream) {
    sz_unused_(unused_module);
    return stream_freed_(sz_stream_free_cuda, stream, "stream_free_cuda()");
}

static PyObject *stream_init_rocm(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return stream_created_(sz_stream_init_rocm, ordinal, "stream_init_rocm()");
}

static PyObject *stream_free_rocm(PyObject *unused_module, PyObject *stream) {
    sz_unused_(unused_module);
    return stream_freed_(sz_stream_free_rocm, stream, "stream_free_rocm()");
}

static PyObject *stream_init_metal(PyObject *unused_module, PyObject *ordinal) {
    sz_unused_(unused_module);
    return stream_created_(sz_stream_init_metal, ordinal, "stream_init_metal()");
}

static PyObject *stream_free_metal(PyObject *unused_module, PyObject *stream) {
    sz_unused_(unused_module);
    return stream_freed_(sz_stream_free_metal, stream, "stream_free_metal()");
}

static char const doc_synchronize[] =                                                                    //
    "Wait for everything enqueued on one stream, releasing the GIL meanwhile.\n\n"                       //
    "A GPU engine's verbs enqueue and return, so their outputs are read, and their inputs freed, only\n" //
    "after this returns. Returns at once for CPU capabilities.\n\n"                                      //
    "Args:\n"                                                                                            //
    "    capabilities (Capability): A producer's mask, which names the vendor.\n"                        //
    "    stream (int, optional): A stream of that vendor as an integer, or None for the default.\n\n"    //
    "Raises:\n"                                                                                          //
    "    BufferError: The stream belongs to another device.\n"                                           //
    "    RuntimeError: A launch on the stream failed, or the device does not answer.\n\n"                //
    "Signature:\n"                                                                                       //
    "    >>> def synchronize(capabilities, stream=None) -> None: ...";

static PyObject *module_synchronize(PyObject *unused_module, PyObject *const *args, Py_ssize_t positional_args_count,
                                    PyObject *args_names_tuple) {
    sz_unused_(unused_module);
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "synchronize() takes at most 2 positional arguments, got %zd",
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
        if (!slot) return PyErr_Format(PyExc_TypeError, "synchronize() got an unexpected keyword argument '%U'", key);
        if (*slot) return PyErr_Format(PyExc_TypeError, "synchronize() got multiple values for argument '%U'", key);
        *slot = args[positional_args_count + keyword_index];
    }
    if (!capabilities_object) {
        PyErr_SetString(PyExc_TypeError, "synchronize() missing required argument 'capabilities'");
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
        sz_py_raise_status(status, "synchronize()");
        return NULL;
    }
    Py_RETURN_NONE;
}

/** Bytes in the unified memory of one capability group, made by @c copy, freed by @c allocator. */
typedef struct {
    PyObject ob_base;

    /** The first byte, or null when empty. */
    sz_ptr_t data;
    sz_size_t length;
    sz_allocator_t allocator;
} UnifiedBuffer;

static void UnifiedBuffer_dealloc(UnifiedBuffer *self) {
    // A null stream, as `Strings` frees its copies, since the block's own stream may be gone.
    if (self->data) self->allocator.free(self->data, self->length, self->allocator.handle, NULL);
    sz_py_free_(self);
}

static int UnifiedBuffer_getbuffer(UnifiedBuffer *self, Py_buffer *view, int flags) {
    return PyBuffer_FillInfo(view, (PyObject *)self, self->data, (Py_ssize_t)self->length, 0, flags);
}

static char const doc_UnifiedBuffer[] =                                                             //
    "Writable bytes in the unified memory of one capability group, which only `copy` makes.\n\n"    //
    "Engines of those capabilities read and write it in place, and the host reads and writes it\n"  //
    "through `memoryview`, cast to the shape a verb takes. The block is freed with the object.\n\n" //
    "Example:\n"                                                                                    //
    "    >>> distances = sz.copy(bytearray(16), sz.capabilities_enabled_cpu())\n"                   //
    "    >>> memoryview(distances).cast('Q', (1, 2)).tolist()\n"                                    //
    "    [[0, 0]]";

static PyTypeObject *UnifiedBufferType;

static PyType_Slot UnifiedBufferType_slots[] = {
    {Py_tp_doc, (void *)doc_UnifiedBuffer},
    {Py_tp_dealloc, (void *)UnifiedBuffer_dealloc},
    {Py_bf_getbuffer, (void *)UnifiedBuffer_getbuffer},
    {0, NULL},
};

static PyType_Spec UnifiedBufferType_spec = {
    .name = "stringzilla.UnifiedBuffer",
    .basicsize = sizeof(UnifiedBuffer),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = UnifiedBufferType_slots,
};

static char const doc_copy[] =                                                                         //
    "Copy any buffer into a new block of the unified memory of `capabilities`, in C order.\n\n"        //
    "No verb allocates, so this is where memory a GPU engine reads or writes comes from: the host\n"   //
    "heap for CPU capabilities, managed memory on CUDA and ROCm, a shared buffer on Metal.\n\n"        //
    "Args:\n"                                                                                          //
    "    buffer (Buffer): Any object exporting the buffer protocol, like bytes or a NumPy array.\n"    //
    "    capabilities (Capability): A producer's mask, which names the vendor.\n"                      //
    "    stream (int, optional): A stream of that vendor as an integer, naming the device the block\n" //
    "        is made on, or None for the default.\n\n"                                                 //
    "Returns:\n"                                                                                       //
    "    UnifiedBuffer: The bytes of `buffer`, writable, owning their block.\n\n"                      //
    "Raises:\n"                                                                                        //
    "    RuntimeError: This build lacks the vendor, or its device does not answer.\n"                  //
    "    MemoryError: The block could not be allocated.\n\n"                                           //
    "Example:\n"                                                                                       //
    "    >>> bytes(sz.copy(b'kitten', sz.capabilities_enabled_cpu()))\n"                               //
    "    b'kitten'\n\n"                                                                                //
    "Signature:\n"                                                                                     //
    "    >>> def copy(buffer, capabilities, *, stream=None) -> sz.UnifiedBuffer: ...";

static PyObject *module_copy(PyObject *unused_module, PyObject *const *args, Py_ssize_t positional_args_count,
                             PyObject *args_names_tuple) {
    sz_unused_(unused_module);
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "copy() takes at most 2 positional arguments, got %zd", positional_args_count);
        return NULL;
    }
    PyObject *buffer_object = positional_args_count > 0 ? args[0] : NULL;
    PyObject *capabilities_object = positional_args_count > 1 ? args[1] : NULL;
    PyObject *stream_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t keyword_index = 0; keyword_index < args_names_count; ++keyword_index) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, keyword_index);
        PyObject **slot = PyUnicode_CompareWithASCIIString(key, "buffer") == 0         ? &buffer_object
                          : PyUnicode_CompareWithASCIIString(key, "capabilities") == 0 ? &capabilities_object
                          : PyUnicode_CompareWithASCIIString(key, "stream") == 0       ? &stream_object
                                                                                       : NULL;
        if (!slot) return PyErr_Format(PyExc_TypeError, "copy() got an unexpected keyword argument '%U'", key);
        if (*slot) return PyErr_Format(PyExc_TypeError, "copy() got multiple values for argument '%U'", key);
        *slot = args[positional_args_count + keyword_index];
    }
    if (!buffer_object || !capabilities_object) {
        PyErr_Format(PyExc_TypeError, "copy() missing required argument '%s'",
                     buffer_object ? "capabilities" : "buffer");
        return NULL;
    }
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    sz_stream_t stream = NULL;
    if (sz_py_export_stream(stream_object, &stream) != 0) return NULL;

    Py_buffer source;
    if (PyObject_GetBuffer(buffer_object, &source, PyBUF_FULL_RO) != 0) return NULL;
    UnifiedBuffer *result = PyObject_New(UnifiedBuffer, UnifiedBufferType);
    if (!result) {
        PyBuffer_Release(&source);
        return NULL;
    }
    result->data = NULL, result->length = (sz_size_t)source.len;
    sz_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = sz_allocator_init_unified_best(&result->allocator, (sz_capability_t)bits);
    if (status == sz_success_k && result->length) {
        result->data = (sz_ptr_t)result->allocator.allocate(result->length, result->allocator.handle, stream);
        if (!result->data) status = sz_bad_alloc_k;
    }
    Py_END_ALLOW_THREADS;
    int failed = status != sz_success_k;
    if (failed) sz_py_raise_status(status, "copy()");
    else if (result->length) failed = PyBuffer_ToContiguous(result->data, &source, source.len, 'C');
    PyBuffer_Release(&source);
    if (failed) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject *)result;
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
    PyObject *enum_module = members ? PyImport_ImportModule("enum") : NULL;
    PyObject *int_flag = enum_module ? PyObject_GetAttrString(enum_module, "IntFlag") : NULL;
    PyObject *enum_name = int_flag ? PyUnicode_FromString("Capability") : NULL;
    PyObject *int_flag_args = enum_name ? PyTuple_Pack(2, enum_name, members) : NULL;
    // Without `module`, the enum takes the import machinery's module name and cannot unpickle
    PyObject *module_name = int_flag_args ? PyUnicode_FromString("stringzilla") : NULL;
    PyObject *int_flag_kwargs = module_name ? PyDict_New() : NULL;
    if (int_flag_kwargs && PyDict_SetItemString(int_flag_kwargs, "module", module_name) < 0) Py_CLEAR(int_flag_kwargs);
    PyObject *type = int_flag_kwargs ? PyObject_Call(int_flag, int_flag_args, int_flag_kwargs) : NULL;
    Py_XDECREF(int_flag_kwargs);
    Py_XDECREF(module_name);
    Py_XDECREF(int_flag_args);
    Py_XDECREF(enum_name);
    Py_XDECREF(int_flag);
    Py_XDECREF(enum_module);
    Py_XDECREF(members);
    return type;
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
    if (!stream_object || stream_object == Py_None) {
        *stream = NULL;
        return 0;
    }
    if (!PyLong_Check(stream_object)) {
        PyErr_SetString(PyExc_TypeError, "stream must be an int holding a device stream handle");
        return -1;
    }
    *stream = PyLong_AsVoidPtr(stream_object);
    if (PyErr_Occurred()) return -1;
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

/** The <tt>stringzilla.Workspace</tt> named tuple of @c sz_workspace_t fields, built at import. */
static PyTypeObject *WorkspaceType = NULL;

static PyStructSequence_Field workspace_fields[] = {
    {"fastest_bytes", "The default to allocate, 0 when the call never takes scratch."},
    {"smallest_bytes", "The least accepted, 0 when a slower path runs without scratch."},
    {"bytes_per_slot", "Bytes per additional unit of concurrent work, or 0 for fixed scratch sizes."},
    {NULL, NULL},
};

static PyStructSequence_Desc workspace_description = {
    "stringzilla.Workspace",
    "The scratch a call accepts: `smallest_bytes`, any size from `fastest_bytes` up, and, when\n"   //
    "`bytes_per_slot` is not 0, every size between them. Allocating `fastest_bytes` runs at full\n" //
    "speed. Both sizes already hold the alignment slack of a buffer starting anywhere.",
    workspace_fields,
    3,
};

PyObject *sz_py_workspace_from_record(sz_workspace_t const *record) {
    sz_size_t const fields[3] = {sz_py_workspace_span(record->fastest_bytes),
                                 sz_py_workspace_span(record->smallest_bytes), record->bytes_per_slot};
    PyObject *workspace = PyStructSequence_New(WorkspaceType);
    for (Py_ssize_t index = 0; workspace && index != 3; ++index) {
        PyObject *const size = PyLong_FromSize_t(fields[index]);
        if (size) PyStructSequence_SetItem(workspace, index, size);
        else Py_CLEAR(workspace);
    }
    return workspace;
}

int sz_py_workspace_open(sz_py_workspace_t *workspace, PyObject *object, sz_size_t needed, sz_capability_t capability) {
    workspace->view.obj = NULL, workspace->data = workspace->allocated = NULL;
    workspace->bytes = workspace->allocated_bytes = 0;
    if (!object || object == Py_None) return 1;
    // A GPU reaches only the unified memory `copy` made with its own vendor's allocator
    if (capability > sz_cap_cpus_k) {
        sz_allocator_t reaching;
        UnifiedBuffer const *unified = PyObject_TypeCheck(object, UnifiedBufferType) ? (UnifiedBuffer const *)object
                                                                                     : NULL;
        if (!unified || sz_allocator_init_unified_best(&reaching, capability) != sz_success_k ||
            unified->allocator.allocate != reaching.allocate) {
            PyErr_SetString(PyExc_ValueError, "workspace on a GPU must be a UnifiedBuffer its device reaches");
            return 0;
        }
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
    if (!workspace->data) {
        sz_status_t const status = sz_allocator_init_unified_best(&workspace->allocator, capability);
        if (status != sz_success_k) return status;
        workspace->allocated = workspace->allocator.allocate(bytes, workspace->allocator.handle, stream);
        if (!workspace->allocated) return sz_bad_alloc_k;
        workspace->data = workspace->allocated, workspace->bytes = workspace->allocated_bytes = bytes;
        return sz_success_k;
    }
    sz_size_t const padding = (sz_default_alignment_k - (sz_size_t)workspace->data % sz_default_alignment_k) %
                              sz_default_alignment_k;
    sz_size_t const usable = workspace->bytes > padding ? workspace->bytes - padding : 0;
    workspace->data = (sz_ptr_t)workspace->data + padding, workspace->bytes = usable;
    return sz_success_k;
}

void sz_py_workspace_end(sz_py_workspace_t *workspace, sz_stream_t stream) {
    if (workspace->allocated)
        workspace->allocator.free(workspace->allocated, workspace->allocated_bytes, workspace->allocator.handle,
                                  stream);
    workspace->allocated = NULL;
}

void sz_py_workspace_close(sz_py_workspace_t *workspace) { PyBuffer_Release(&workspace->view); }

#pragma endregion Engine Arguments

static PyMethodDef stringzilla_methods[] = {
    // Basic `str`, `bytes`, and `bytearray`-like functionality
    {"contains", (PyCFunction)String_like_contains, STRINGZILLA_METHOD_FLAGS, doc_contains},
    {"count", (PyCFunction)String_like_count, STRINGZILLA_METHOD_FLAGS, doc_count},
    {"splitlines", (PyCFunction)String_like_splitlines, STRINGZILLA_METHOD_FLAGS, doc_splitlines},
    {"startswith", (PyCFunction)String_like_startswith, STRINGZILLA_METHOD_FLAGS, doc_startswith},
    {"endswith", (PyCFunction)String_like_endswith, STRINGZILLA_METHOD_FLAGS, doc_endswith},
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
    {"find_first_of", (PyCFunction)String_like_find_first_of, STRINGZILLA_METHOD_FLAGS, doc_find_first_of},
    {"find_last_of", (PyCFunction)String_like_find_last_of, STRINGZILLA_METHOD_FLAGS, doc_find_last_of},
    {"find_first_not_of", (PyCFunction)String_like_find_first_not_of, STRINGZILLA_METHOD_FLAGS, doc_find_first_not_of},
    {"find_last_not_of", (PyCFunction)String_like_find_last_not_of, STRINGZILLA_METHOD_FLAGS, doc_find_last_not_of},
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
    {"utf8_codepoints", (PyCFunction)String_like_utf8_codepoints, STRINGZILLA_METHOD_FLAGS, doc_utf8_codepoints},
    {"utf8_graphemes", (PyCFunction)String_like_utf8_graphemes, STRINGZILLA_METHOD_FLAGS, doc_utf8_graphemes},
    {"utf8_sentences", (PyCFunction)String_like_utf8_sentences, STRINGZILLA_METHOD_FLAGS, doc_utf8_sentences},
    {"utf8_linebreaks", (PyCFunction)String_like_utf8_linebreaks, STRINGZILLA_METHOD_FLAGS, doc_utf8_linebreaks},
    {"utf8_uncased_fold", (PyCFunction)String_like_utf8_uncased_fold, STRINGZILLA_METHOD_FLAGS, doc_utf8_uncased_fold},
    {"utf8_norm", (PyCFunction)String_like_utf8_norm, STRINGZILLA_METHOD_FLAGS, doc_utf8_norm},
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

    // Capability and stream producers, the only calls taking an ordinal, and the stream join
    {"capabilities_detected_cpu", capabilities_detected_cpu, METH_NOARGS, doc_capabilities_detected_cpu},
    {"capabilities_compiled_cpu", capabilities_compiled_cpu, METH_NOARGS, doc_capabilities_compiled_cpu},
    {"capabilities_enabled_cpu", capabilities_enabled_cpu, METH_NOARGS, doc_capabilities_enabled_cpu},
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
    {"stream_init_cuda", stream_init_cuda, METH_O, doc_stream_init_gpu},
    {"stream_free_cuda", stream_free_cuda, METH_O, doc_stream_free_gpu},
    {"stream_init_rocm", stream_init_rocm, METH_O, doc_stream_init_gpu},
    {"stream_free_rocm", stream_free_rocm, METH_O, doc_stream_free_gpu},
    {"stream_init_metal", stream_init_metal, METH_O, doc_stream_init_gpu},
    {"stream_free_metal", stream_free_metal, METH_O, doc_stream_free_gpu},
    {"synchronize", (PyCFunction)module_synchronize, STRINGZILLA_METHOD_FLAGS, doc_synchronize},
    {"copy", (PyCFunction)module_copy, STRINGZILLA_METHOD_FLAGS, doc_copy},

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
    {"UnifiedBuffer", &UnifiedBufferType, &UnifiedBufferType_spec},
    {"FindSplits", &FindSplitsType, &FindSplitsType_spec},
    {"Utf8SplitNewlines", &Utf8SplitNewlinesType, &Utf8SplitNewlinesType_spec},
    {"Utf8Newlines", &Utf8NewlinesType, &Utf8NewlinesType_spec},
    {"Utf8SplitWhitespaces", &Utf8SplitWhitespacesType, &Utf8SplitWhitespacesType_spec},
    {"Utf8Whitespaces", &Utf8WhitespacesType, &Utf8WhitespacesType_spec},
    {"Utf8SplitDelimiters", &Utf8SplitDelimitersType, &Utf8SplitDelimitersType_spec},
    {"Utf8Delimiters", &Utf8DelimitersType, &Utf8DelimitersType_spec},
    {"Utf8Wordbreaks", &Utf8WordbreaksType, &Utf8WordbreaksType_spec},
    {NULL, &Utf8CodepointsType, &Utf8CodepointsType_spec},
    {NULL, &Utf8GraphemesType, &Utf8GraphemesType_spec},
    {NULL, &Utf8SentencesType, &Utf8SentencesType_spec},
    {NULL, &Utf8LinebreaksType, &Utf8LinebreaksType_spec},
    {NULL, &Utf8UncasedMatchesType, &Utf8UncasedMatchesType_spec},
    {"Hasher", &HasherType, &HasherType_spec},
    {"Sha256", &Sha256Type, &Sha256Type_spec, &HasherMetaType},
    {"Sha256s", &Sha256sType, &Sha256sType_spec, &HasherMetaType},
    {"Aes256CtrKey", &Aes256CtrKeyType, &Aes256CtrKeyType_spec},
    {"Aes256GcmKey", &Aes256GcmKeyType, &Aes256GcmKeyType_spec},
    {"Aes256GcmEncryptor", &Aes256GcmEncryptorType, &Aes256GcmEncryptorType_spec},
    {"Aes256GcmDecryptor", &Aes256GcmDecryptorType, &Aes256GcmDecryptorType_spec},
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
        .sz_py_replace_strings_allocator = sz_py_replace_strings_allocator,
    };
    if (PyModule_AddObject(m, "_sz_py_api", PyCapsule_New(&sz_py_api, "_sz_py_api", NULL)) < 0) goto failed;

    return m;

failed:
    Py_DECREF(m);
    return NULL;
}
