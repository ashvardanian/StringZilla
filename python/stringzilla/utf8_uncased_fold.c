/**
 *  @file python/stringzilla/utf8_uncased_fold.c
 *  @author Ash Vardanian
 *  @date November 24, 2025
 *  @brief Unicode case folding of UTF-8 text.
 */
#include "stringzilla.h"

char const doc_utf8_uncased_fold[] =                                                                     //
    "Apply Unicode case folding to a UTF-8 string.\n"                                                    //
    "\n"                                                                                                 //
    "Case folding normalizes text for uncased comparisons,\n"                                            //
    "handling one-to-many expansions, like German sharp S to 'ss'.\n"                                    //
    "\n"                                                                                                 //
    "Args:\n"                                                                                            //
    "    text (String or str or bytes): The input UTF-8 string.\n"                                       //
    "    validate (bool): If True, validate UTF-8 before processing. Default: False.\n"                  //
    "    capabilities (Capability, optional): Capabilities to run, by default the CPU's enabled ones.\n" //
    "\n"                                                                                                 //
    "Returns:\n"                                                                                         //
    "    bytes: The case-folded UTF-8 string.\n"                                                         //
    "\n"                                                                                                 //
    "Example:\n"                                                                                         //
    "    >>> sz.utf8_uncased_fold('HELLO')\n"                                                            //
    "    b'hello'\n"                                                                                     //
    "    >>> sz.utf8_uncased_fold('Stra\\u00dfe')  # German sharp S\n"                                   //
    "    b'strasse'";

PyObject *String_like_utf8_uncased_fold(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                        PyObject *args_names_tuple) {
    int is_member = self != NULL && PyObject_TypeCheck(self, StringType);
    Py_ssize_t nargs_expected = !is_member; // 0 if method, 1 if module function
    int validate = 0;                       // Default: no validation
    PyObject *capabilities_object = NULL;

    if (positional_args_count != nargs_expected) {
        PyErr_Format(PyExc_TypeError, "utf8_uncased_fold() takes exactly %zd positional argument(s)", nargs_expected);
        return NULL;
    }

    // Parse optional 'validate' keyword argument
    if (args_names_tuple) {
        Py_ssize_t nkwargs = PyTuple_Size(args_names_tuple);
        for (Py_ssize_t i = 0; i < nkwargs; ++i) {
            PyObject *key = PyTuple_GetItem(args_names_tuple, i);
            if (PyUnicode_CompareWithASCIIString(key, "validate") == 0) {
                PyObject *val = args[positional_args_count + i];
                validate = PyObject_IsTrue(val);
                if (validate < 0) return NULL;
            }
            else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) {
                capabilities_object = args[positional_args_count + i];
            }
            else {
                PyErr_Format(PyExc_TypeError, "utf8_uncased_fold() got unexpected keyword argument '%U'", key);
                return NULL;
            }
        }
    }

    PyObject *str_obj = is_member ? self : args[0];
    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;

    sz_string_view_t str;
    if (!sz_py_export_string_like(str_obj, &str.start, &str.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }

    int const allow_threads = str.length >= sz_py_gil_release_threshold_k && sz_py_buffer_is_immutable_(str_obj);

    // Validate UTF-8 input only if requested
    if (validate) {
        sz_cptr_t malformed = STRINGZILLA_NULL_CHAR;
        sz_status_t validation_status = sz_success_k;
        if (allow_threads) {
            Py_BEGIN_ALLOW_THREADS;
            validation_status = sz_utf8_find_malformed_best(str.start, str.length, &malformed, capabilities, NULL);
            Py_END_ALLOW_THREADS;
        }
        else { validation_status = sz_utf8_find_malformed_best(str.start, str.length, &malformed, capabilities, NULL); }
        if (validation_status != sz_success_k) {
            sz_py_raise_status(validation_status, "utf8_uncased_fold()");
            return NULL;
        }
        if (malformed != STRINGZILLA_NULL_CHAR) {
            PyErr_SetString(PyExc_ValueError, "Input is not valid UTF-8");
            return NULL;
        }
    }

    // Allocate buffer with 3x capacity for maximum expansion (e.g., some Greek characters)
    sz_size_t max_result_length = str.length * 3;
    if (max_result_length == 0) { return PyBytes_FromStringAndSize("", 0); }

    PyObject *result_bytes = PyBytes_FromStringAndSize(NULL, max_result_length);
    if (!result_bytes) return NULL;

    sz_ptr_t destination = (sz_ptr_t)PyBytes_AsString(result_bytes);
    sz_size_t actual_length = 0;
    sz_status_t status = sz_success_k;
    if (allow_threads) {
        Py_BEGIN_ALLOW_THREADS;
        status = sz_utf8_uncased_fold_best(str.start, str.length, destination, &actual_length, capabilities, NULL);
        Py_END_ALLOW_THREADS;
    }
    else { status = sz_utf8_uncased_fold_best(str.start, str.length, destination, &actual_length, capabilities, NULL); }
    if (status != sz_success_k) {
        Py_DECREF(result_bytes);
        sz_py_raise_status(status, "utf8_uncased_fold()");
        return NULL;
    }

    // Copy down to the actual length, as the limited API cannot shrink a bytes object
    if (actual_length < max_result_length) {
        PyObject *exact_bytes = PyBytes_FromStringAndSize(destination, (Py_ssize_t)actual_length);
        Py_DECREF(result_bytes);
        result_bytes = exact_bytes;
    }

    return result_bytes;
}
