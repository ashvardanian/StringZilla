/**
 *  @file python/stringzilla/sort.c
 *  @author Ash Vardanian
 *  @date September 23, 2023
 *  @brief Argument-sorting of string sequences.
 */
#include "stringzilla.h" // `sz_status_t`, `Strings`

/** Dispatches to the byte-wise or Unicode case-folded sort_order backend. */
sz_status_t Strings_run_sort_order_(sz_bool_t uncased, sz_strings_view_t const *strings, sz_size_t *order,
                                    sz_size_t top, sz_bool_t reverse, sz_capability_t capabilities) {
    return uncased ? sz_sort_uncased_order_best(strings, top, reverse, order, NULL, capabilities, NULL)
                   : sz_sort_order_best(strings, top, reverse, order, NULL, capabilities, NULL);
}

char const doc_sort_order[] =                                                                             //
    "sort_order(*, reverse=False, uncased=False, top=None, out=None,\n"                                   //
    "    capabilities=None) -> tuple | buffer\n"                                                          //
    "\n"                                                                                                  //
    "Return the stable permutation of indices that sorts the Strings, like\n"                             //
    "`sorted(range(len(strings)), key=strings.__getitem__)`, copying no strings.\n"                       //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  reverse (bool, optional): Sort in descending order. Defaults to False.\n"                          //
    "  uncased (bool, optional): Order by Unicode case-folding. Defaults to False.\n"                     //
    "  top (int, optional): Keep only the `top` leading indices. Defaults to None, keeping all.\n"        //
    "  out (buffer, optional): Writable, C-contiguous buffer of pointer-width unsigned integers "         //
    "like numpy.uintp to receive the indices with zero allocation. "                                      //
    "Defaults to None.\n"                                                                                 //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  tuple[int, ...]: The sorting permutation, or `out` itself when an `out` buffer is given.\n"        //
    "Example:\n"                                                                                          //
    "  >>> sz.Strings(['banana', 'apple', 'cherry']).sort_order()\n"                                      //
    "  (1, 0, 2)";

/** Returns the tuple of indices permuting a @c Strings object into sorted order. With `top=k`,
 *  returns just the @c k leading indices (top-K). */
PyObject *Strings_sort_order(Strings *self, PyObject *const *args, Py_ssize_t positional_args_count,
                             PyObject *args_names_tuple) {

    sz_bool_t reverse = sz_false_k, uncased = sz_false_k;
    sz_size_t top = self->tape.count;
    PyObject *out_obj = NULL;
    if (positional_args_count != 0) {
        PyErr_SetString(PyExc_TypeError, "sort_order() takes no positional arguments");
        return NULL;
    }

    PyObject *reverse_obj = NULL, *uncased_obj = NULL, *top_obj = NULL, *capabilities_object = NULL;
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t i = 0; i < args_names_count; ++i) {
        PyObject *key = PyTuple_GetItem(args_names_tuple, i);
        PyObject *value = args[positional_args_count + i];
        if (PyUnicode_CompareWithASCIIString(key, "reverse") == 0) { reverse_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "uncased") == 0) { uncased_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "top") == 0) { top_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) { capabilities_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "sort_order() got an unexpected keyword argument '%U'", key);
            return NULL;
        }
    }
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;
    if (reverse_obj) {
        if (!PyBool_Check(reverse_obj)) {
            PyErr_SetString(PyExc_TypeError, "sort_order(): reverse must be a bool");
            return NULL;
        }
        reverse = (sz_bool_t)(PyObject_IsTrue(reverse_obj) != 0);
    }
    if (uncased_obj) {
        if (!PyBool_Check(uncased_obj)) {
            PyErr_SetString(PyExc_TypeError, "sort_order(): uncased must be a bool");
            return NULL;
        }
        uncased = (sz_bool_t)(PyObject_IsTrue(uncased_obj) != 0);
    }
    if (top_obj && top_obj != Py_None) {
        if (!PyLong_Check(top_obj)) {
            PyErr_SetString(PyExc_TypeError, "sort_order(): top must be an int or None");
            return NULL;
        }
        Py_ssize_t top_value = PyLong_AsSsize_t(top_obj);
        if (top_value == -1 && PyErr_Occurred()) return NULL;
        if (top_value < 0) {
            PyErr_SetString(PyExc_ValueError, "sort_order(): top must be non-negative");
            return NULL;
        }
        top = (sz_size_t)top_value;
    }

    sz_size_t const count = self->tape.count;
    // With `top` set, only the leading `top` indices are ordered, so we expose just those.
    sz_size_t const result_count = top < count ? top : count;

    // Optionally bind a caller-provided output buffer of `sz_size_t` for a zero-allocation path.
    Py_buffer out_view = {0};
    if (out_obj == Py_None) out_obj = NULL;
    if (out_obj) {
        if (sz_py_export_contiguous_buffer(out_obj, "out", PyBUF_CONTIG, (Py_ssize_t)sizeof(sz_size_t), result_count,
                                           &out_view) != 0)
            return NULL;
    }

    // The backend writes a full permutation of `[0, count)` even for top-k, so the `order` buffer must
    // hold `count` indices. For a full sort the result *is* that permutation, so we can sort straight into
    // the caller's buffer; for top-k we sort into a scratch allocation and copy out only the leading `top`,
    // never writing past `result_count` of the caller's buffer.
    sz_bool_t const sort_into_out = out_obj && result_count == count;
    sz_size_t *order = sort_into_out ? (sz_size_t *)out_view.buf : (sz_size_t *)malloc(sizeof(sz_size_t) * count);
    PyObject *result = NULL;
    if (!order && count) {
        PyErr_NoMemory();
        goto cleanup;
    }

    // Call our sorting algorithm (`reverse` and `uncased` are handled natively).
    sz_strings_view_t strings;
    sz_strings_from_span(&self->tape, &strings);
    // Skip an empty result: the kernels take a zero `top` for a full sort, and report the zero-byte
    // scratch of an empty collection as a failed allocation.
    sz_status_t status = result_count ? Strings_run_sort_order_(uncased, &strings, order, top, reverse, capabilities)
                                      : sz_success_k;
    if (status != sz_success_k) {
        sz_py_raise_status(status, "sort_order()");
        goto cleanup;
    }

    if (out_obj) {
        if (!sort_into_out) memcpy(out_view.buf, order, result_count * sizeof(sz_size_t));
        result = Py_NewRef(out_obj);
        goto cleanup;
    }

    result = PyTuple_New(result_count);
    for (sz_size_t i = 0; result && i < result_count; ++i) {
        PyObject *const index = PyLong_FromSize_t(order[i]);
        if (index) PyTuple_SetItem(result, i, index);
        else Py_CLEAR(result);
    }

cleanup:
    if (!sort_into_out) free(order);
    PyBuffer_Release(&out_view);
    return result;
}
