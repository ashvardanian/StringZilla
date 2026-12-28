/**
 *  @file python/stringzilla/utf8_boundaries.c
 *  @author Ash Vardanian
 *  @date August 7, 2026
 *  @brief The shared iterator machinery behind the four UAX segmenters.
 */
#include "stringzilla.h" // `UTF8Boundaries`

PyObject *UTF8Boundaries_make_(PyTypeObject *type, char const *name, sz_py_segmenter_t segmenter, PyObject *self,
                               PyObject *const *args, Py_ssize_t positional_args_count, PyObject *args_names_tuple) {

    int const is_member = self != NULL && PyObject_TypeCheck(self, StringType);
    if (positional_args_count != !is_member) {
        PyErr_Format(
            PyExc_TypeError,
            is_member ? "%s() takes no positional arguments, got %zd" : "%s() takes one positional argument, got %zd",
            name, positional_args_count);
        return NULL;
    }
    PyObject *const text_obj = is_member ? self : args[0];
    if (args_names_tuple && PyTuple_Size(args_names_tuple)) {
        PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument '%U'", name,
                     PyTuple_GetItem(args_names_tuple, 0));
        return NULL;
    }

    sz_string_view_t text_view;
    if (PyObject_TypeCheck(text_obj, StringType)) {
        String *str_obj = (String *)text_obj;
        text_view = str_obj->memory;
    }
    else if (PyUnicode_Check(text_obj)) {
        Py_ssize_t signed_length;
        text_view.start = PyUnicode_AsUTF8AndSize(text_obj, &signed_length);
        if (!text_view.start) return NULL;
        text_view.length = (sz_size_t)signed_length;
    }
    else if (PyBytes_Check(text_obj)) {
        text_view.start = PyBytes_AsString(text_obj);
        text_view.length = (sz_size_t)PyBytes_Size(text_obj);
    }
    else {
        PyErr_SetString(PyExc_TypeError, "Expected str, bytes, or String");
        return NULL;
    }

    UTF8Boundaries *iter = PyObject_New(UTF8Boundaries, type);
    if (!iter) return PyErr_NoMemory();

    iter->text_obj = text_obj;
    Py_INCREF(text_obj);
    iter->start = text_view.start;
    iter->end = text_view.start + text_view.length;
    iter->segmenter = segmenter;
    iter->batch_count = 0;
    iter->batch_index = 0;

    return (PyObject *)iter;
}

PyObject *UTF8Boundaries_next_(UTF8Boundaries *self) {
    if (self->batch_index == self->batch_count) {
        if (self->start == self->end) return NULL;
        sz_status_t const status = self->segmenter(self->start, (sz_size_t)(self->end - self->start),
                                                   self->batch_lengths, sz_iterators_default_steps_k,
                                                   &self->batch_count, sz_cap_cpus_k, NULL);
        self->batch_index = 0;
        if (status != sz_success_k) {
            self->batch_count = 0;
            sz_py_raise_status(status, "__next__()");
            return NULL;
        }
    }

    sz_cptr_t const segment_start = self->start;
    sz_size_t const segment_length = self->batch_lengths[self->batch_index++];
    self->start += segment_length;

    String *result_obj = String_alloc_();
    if (result_obj == NULL) return PyErr_NoMemory();

    result_obj->memory.start = segment_start;
    result_obj->memory.length = segment_length;
    result_obj->parent = self->text_obj;
    Py_INCREF(self->text_obj);

    return (PyObject *)result_obj;
}

void UTF8Boundaries_dealloc_(UTF8Boundaries *self) {
    Py_XDECREF(self->text_obj);
    sz_py_free_(self);
}

PyObject *UTF8Boundaries_iterate_(PyObject *self) {
    Py_INCREF(self);
    return self;
}
