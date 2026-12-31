/**
 *  @file python/stringzilla/shared.c
 *  @author Ash Vardanian
 *  @date September 16, 2023
 *  @brief The @c String and @c Strings free-lists and the argument-export helpers.
 */
#include "stringzilla.h" // `String`

/** Reach the per-interpreter free-list state, or @c NULL before registration / during teardown. */
stringzilla_state_t *stringzilla_state_(void) {
    PyObject *module = PyState_FindModule(&stringzilla_module);
    return module ? (stringzilla_state_t *)PyModule_GetState(module) : NULL;
}

/** Allocate a blank @c String header, reusing a cached one from the free-list when available. */
String *String_alloc_(void) {
    stringzilla_state_t *state = stringzilla_state_();
    if (state) sz_freelist_lock_(state);
    if (state && state->string_freelist_head) {
        String *self = state->string_freelist_head;
        state->string_freelist_head = (String *)self->parent; // Unlink (the dead `parent` held `next`).
        state->string_freelist_count--;
        sz_freelist_unlock_(state);
        PyObject_Init((PyObject *)self, StringType); // Refcount back to 1 and the type reference retaken.
        self->parent = NULL;
        self->memory.start = NULL;
        self->memory.length = 0;
        return self;
    }
    if (state) sz_freelist_unlock_(state);
    return (String *)PyType_GenericAlloc(StringType, 0); // Fresh header (zero-initialized); NULL propagates on OOM.
}

/** Allocate a blank @c Strings header, reusing a cached one from the free-list when available. */
Strings *Strings_alloc_(void) {
    stringzilla_state_t *state = stringzilla_state_();
    if (state) sz_freelist_lock_(state);
    if (state && state->strings_freelist_head) {
        Strings *self = state->strings_freelist_head;
        state->strings_freelist_head = (Strings *)self->parent; // Unlink (the dead `parent` held `next`).
        state->strings_freelist_count--;
        sz_freelist_unlock_(state);
        PyObject_Init((PyObject *)self, StringsType); // Refcount back to 1 and the type reference retaken.
        // Restore `tp_alloc`'s zero-init, so an early error path deallocs a tape holding no blocks
        self->tape = (sz_strings_span_t) {0};
        self->parent = NULL;
        return self;
    }
    if (state) sz_freelist_unlock_(state);
    return (Strings *)PyType_GenericAlloc(StringsType, 0); // Fresh header (zero-initialized); NULL on OOM.
}

/** Checks if a Python object represents a mutable buffer. Returns @c sz_true_k if the object can
 *  be written to, and @c sz_false_k with a Python exception set if it is immutable. */
sz_bool_t sz_py_is_mutable(PyObject *object) {
    // A `String` is as mutable as the object it views, and without one it owns its memory
    while (PyObject_TypeCheck(object, StringType)) {
        object = ((String *)object)->parent;
        if (!object) return sz_true_k;
    }

    if (PyUnicode_Check(object)) {
        PyErr_SetString(PyExc_TypeError, "str objects are immutable (use bytearray instead)");
        return sz_false_k;
    }
    else if (PyBytes_Check(object)) {
        PyErr_SetString(PyExc_TypeError, "bytes objects are immutable (use bytearray instead)");
        return sz_false_k;
    }
    else if (PyMemoryView_Check(object)) {
        Py_buffer view;
        if (PyObject_GetBuffer(object, &view, PyBUF_FULL_RO) != 0) return sz_false_k;
        int const readonly = view.readonly;
        PyBuffer_Release(&view);
        if (readonly) {
            PyErr_SetString(PyExc_TypeError, "memoryview is read-only");
            return sz_false_k;
        }
    }
    else if (!PyByteArray_Check(object)) {
        // A `File` maps read-only, and a member of `Strings` may view memory Arrow owns
        PyErr_SetString(PyExc_TypeError, "File objects and members of Strings are immutable (use bytearray instead)");
        return sz_false_k;
    }
    return sz_true_k;
}

/**
 *  @brief Parses an optional @c start or @c end index argument with CPython slice semantics.
 *  @return 1 with the result written to @p result_out, or 0 with a Python exception set.
 *
 *  A @c NULL or @c None object yields @p default_index. A value outside @c ssize_t is clamped to
 *  the representable range, via @c PyNumber_AsSsize_t with a @c NULL exception, instead of raising.
 *  A non-integer leaves a @c TypeError set.
 */
int sz_py_export_optional_index(PyObject *index_obj, Py_ssize_t default_index, Py_ssize_t *result_out) {
    if (index_obj == NULL || index_obj == Py_None) {
        *result_out = default_index;
        return 1;
    }
    *result_out = PyNumber_AsSsize_t(index_obj, NULL);
    return !(*result_out == -1 && PyErr_Occurred());
}

/**
 *  @brief Parses an optional non-negative size argument, like a @c bound.
 *  @return 1 with the result written to @p result_out, or 0 with a Python exception set.
 *
 *  A @c NULL or @c None object yields @p default_size. A non-integer leaves a @c TypeError set,
 *  and a negative or oversized integer an @c OverflowError.
 */
int sz_py_export_optional_size(PyObject *size_object, char const *name, sz_size_t default_size, sz_size_t *result_out) {
    if (size_object == NULL || size_object == Py_None) {
        *result_out = default_size;
        return 1;
    }
    if (!PyLong_Check(size_object)) {
        PyErr_Format(PyExc_TypeError, "%s must be an int or None", name);
        return 0;
    }
    *result_out = (sz_size_t)PyLong_AsSize_t(size_object);
    return !(*result_out == (sz_size_t)-1 && PyErr_Occurred());
}

int sz_py_export_case_sensitivity(PyObject *sensitivity, sz_case_sensitivity_t *result) {
    if (!sensitivity || sensitivity == Py_None) {
        *result = sz_cased_k;
        return 0;
    }
    if (!PyUnicode_Check(sensitivity)) {
        PyErr_SetString(PyExc_TypeError, "case_sensitivity must be a string");
        return -1;
    }
    if (PyUnicode_CompareWithASCIIString(sensitivity, "cased") == 0) {
        *result = sz_cased_k;
        return 0;
    }
    if (PyUnicode_CompareWithASCIIString(sensitivity, "uncased") == 0) {
        *result = sz_uncased_k;
        return 0;
    }
    PyErr_SetString(PyExc_ValueError, "Unknown case sensitivity, expected 'cased' or 'uncased'");
    return -1;
}

sz_size_t sz_py_strings_bytes(sz_strings_view_t const *strings) {
    sz_string_view_t views[sz_strings_block_views_k];
    sz_size_t bytes = 0;
    if (!strings->count) return 0;
    if (strings->layout == sz_strings_u64_tape_k)
        return (sz_size_t)(strings->data.u64_tape.offsets[strings->count] - strings->data.u64_tape.offsets[0]);
    if (strings->layout == sz_strings_u32_tape_k)
        return (sz_size_t)(strings->data.u32_tape.offsets[strings->count] - strings->data.u32_tape.offsets[0]);
    for (sz_size_t index = 0; index != strings->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(strings, index, views);
        bytes = sz_size_saturating_add(bytes, views[index % sz_strings_block_views_k].length);
    }
    return bytes;
}

sz_size_t sz_py_strings_longest(sz_strings_view_t const *strings) {
    sz_string_view_t views[sz_strings_block_views_k];
    sz_size_t longest = 0;
    for (sz_size_t index = 0; index != strings->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(strings, index, views);
        longest = sz_max_of_two(longest, views[index % sz_strings_block_views_k].length);
    }
    return longest;
}

/** Helper function to export a Python string-like object into a @c sz_string_view_t. On failure,
 *  sets a Python exception and returns 0. */
sz_bool_t sz_py_export_string_like(PyObject *object, sz_cptr_t *start, sz_size_t *length) {
    if (PyUnicode_Check(object)) {
        // Handle Python `str` object, which a lone surrogate keeps from encoding
        Py_ssize_t signed_length;
        *start = PyUnicode_AsUTF8AndSize(object, &signed_length);
        if (!*start) return 0;
        *length = (sz_size_t)signed_length;
        return 1;
    }
    else if (PyBytes_Check(object)) {
        // Handle Python `bytes` object
        // https://docs.python.org/3/c-api/bytes.html
        Py_ssize_t signed_length;
        if (PyBytes_AsStringAndSize(object, (sz_ptr_t *)start, &signed_length) == -1) {
            PyErr_SetString(PyExc_ValueError, "Couldn't access `bytes` buffer internals");
            return 0;
        }
        *length = (sz_size_t)signed_length;
        return 1;
    }
    else if (PyByteArray_Check(object)) {
        // Handle Python mutable `bytearray` object
        // https://docs.python.org/3/c-api/bytearray.html
        *start = PyByteArray_AsString(object);
        *length = PyByteArray_Size(object);
        return 1;
    }
    else if (PyObject_TypeCheck(object, StringType)) {
        String *string = (String *)object;
        *start = string->memory.start;
        *length = string->memory.length;
        return 1;
    }
    else if (PyObject_TypeCheck(object, FileType)) {
        File *file = (File *)object;
        *start = file->memory.start;
        *length = file->memory.length;
        return 1;
    }
    else if (PyMemoryView_Check(object)) {
        // Handle Python `memoryview` object
        // https://docs.python.org/3/c-api/memoryview.html
        // https://docs.python.org/3/c-api/buffer.html#c.Py_buffer
        Py_buffer view;
        if (PyObject_GetBuffer(object, &view, PyBUF_FULL_RO) != 0) return 0;
        // Make sure we are dealing with single-byte integral representations
        if (view.itemsize != 1) {
            PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "Only single-byte integral types are supported");
            return 0;
        }
        // Let's make sure the data is contiguous.
        // This can be a bit trickier for high-dimensional arrays, but CPython has a built-in function for that.
        // The flag 'C' stands for C-style-contiguous, which means that the last dimension is contiguous.
        // The flag 'F' stands for Fortran-style-contiguous, which means that the first dimension is contiguous.
        // The flag 'A' stands for any-contiguous, which only means there are no gaps between elements.
        // For byte-level processing that's all we need.
        if (!PyBuffer_IsContiguous(&view, 'A')) {
            PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "The array must be contiguous");
            return 0;
        }

        // The memoryview's own export keeps `buf` valid past this release, while the view lives
        *start = (sz_cptr_t)view.buf;
        *length = (sz_size_t)view.len;
        PyBuffer_Release(&view);
        return 1;
    }
    else {
        PyErr_SetString(PyExc_TypeError, "Unsupported argument layout");
        return 0;
    }
}

/** A plain @c memset over storage that is dead immediately afterwards is precisely the store an
 *  optimizer is licensed to drop, and a dispatched fill can miss its kernel under a narrowed mask.
 *  Writing through a @c volatile pointer makes every byte an observable side effect, so no key
 *  material survives in memory an object or a frame once held. */
void sz_py_wipe_bytes(void *start, sz_size_t length) {
    volatile sz_u8_t *cursor = (volatile sz_u8_t *)start;
    while (length--) *cursor++ = 0;
}

/** Helper function to wrap the current exception with a custom prefix message. An example is
 *  augmenting an argument parsing error with the name of the variable that failed validation. */
void wrap_current_exception(sz_cptr_t comment) {
    // ? `PyErr_GetRaisedException` and `PyErr_SetRaisedException` wrap the current exception
    // ? without overwriting it.
    sz_unused_(comment);
}
