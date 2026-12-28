/**
 *  @file python/stringzilla/utf8_linebreaks.c
 *  @author Ash Vardanian
 *  @date June 20, 2026
 *  @brief UAX-14 line break opportunities in UTF-8 text.
 */
#include "stringzilla.h" // `UTF8Boundaries`

char const doc_utf8_linebreaks[] =                                                      //
    "utf8_linebreaks(string, /)\n"                                                      //
    "\n"                                                                                //
    "Return an iterator yielding segments at line-break opportunities per UAX-14.\n"    //
    "Each segment ends at a line-break opportunity, a soft wrap point.\n"               //
    "For hard-line splitting (str.splitlines()), use utf8_split_newlines().\n"          //
    "\n"                                                                                //
    "Args:\n"                                                                           //
    "    string: The input UTF-8 string to split at line-break opportunities.\n"        //
    "\n"                                                                                //
    "Returns:\n"                                                                        //
    "    Iterator yielding String objects for each line-break-opportunity segment.\n\n" //
    "\n"                                                                                //
    "Example:\n"                                                                        //
    "  >>> # Stream UAX-14 line-break opportunities lazily:\n"                          //
    "  >>> len(list(sz.utf8_linebreaks('a\\nb'))) >= 2\n"                               //
    "  True";

PyObject *String_like_utf8_linebreaks(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                      PyObject *kwnames) {
    return UTF8Boundaries_make_(UTF8LinebreaksType, "utf8_linebreaks", sz_utf8_linebreaks_best, self, args,
                                positional_args_count, kwnames);
}

static char const doc_UTF8Linebreaks[] =                                          //
    "UTF8Linebreaks(string, ...)\n"                                               //
    "\n"                                                                          //
    "UTF-8 aware line-break-opportunity iterator per Unicode UAX-14 algorithm.\n" //
    "Yields String views for each line-break-opportunity segment, a soft wrap.\n" //
    "For hard-line splitting (str.splitlines()), use utf8_split_newlines().\n"    //
    "\n"                                                                          //
    "Created by:\n"                                                               //
    "  - String.utf8_linebreaks()\n"                                              //
    "  - sz.utf8_linebreaks()\n"                                                  //
    "\n"                                                                          //
    "UAX-14 Line_Break rules implemented:\n"                                      //
    "  - LB4-LB6: Mandatory breaks at BK, CR, LF, NL\n"                           //
    "  - LB7-LB8: Spaces and ZWSP break opportunities\n"                          //
    "  - LB9-LB14: Combining marks, opening/closing punctuation\n"                //
    "  - LB15-LB31: Quotation, numbers, words, CJK rules\n\n"                     //
    "\n"                                                                          //
    "Example:\n"                                                                  //
    "  >>> len(list(sz.utf8_linebreaks('a\\nb'))) >= 2\n"                         //
    "  True";

PyTypeObject *UTF8LinebreaksType;

static PyType_Slot UTF8LinebreaksType_slots[] = {
    {Py_tp_dealloc, (void *)UTF8Boundaries_dealloc_},
    {Py_tp_doc, (void *)doc_UTF8Linebreaks},
    {Py_tp_iter, (void *)UTF8Boundaries_iterate_},
    {Py_tp_iternext, (void *)UTF8Boundaries_next_},
    {0, NULL},
};

PyType_Spec UTF8LinebreaksType_spec = {
    .name = "stringzilla.UTF8Linebreaks",
    .basicsize = sizeof(UTF8Boundaries),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = UTF8LinebreaksType_slots,
};
