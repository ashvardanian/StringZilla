/**
 *  @file python/stringzilla/utf8_wordbreaks.c
 *  @author Ash Vardanian
 *  @date November 30, 2025
 *  @brief UAX-29 word segmentation of UTF-8 text.
 */
#include "stringzilla.h"

char const doc_utf8_wordbreaks[] =                                                                       //
    "utf8_wordbreaks(string, /, *, capabilities=None)\n"                                                 //
    "\n"                                                                                                 //
    "Return an iterator yielding words per Unicode UAX-29 word boundary rules.\n"                        //
    "Unlike str.split(), this is UAX-29 compliant and supports all Unicode scripts.\n"                   //
    "\n"                                                                                                 //
    "Args:\n"                                                                                            //
    "    string: The input UTF-8 string to split into words.\n"                                          //
    "    capabilities (Capability, optional): Capabilities to run, by default the CPU's enabled ones.\n" //
    "\n"                                                                                                 //
    "Returns:\n"                                                                                         //
    "    Iterator yielding String objects for each word.\n\n"                                            //
    "\n"                                                                                                 //
    "Example:\n"                                                                                         //
    "  >>> # Stream UAX-29 word tokens lazily:\n"                                                        //
    "  >>> 'world' in (str(w) for w in sz.utf8_wordbreaks('Hi, world'))\n"                               //
    "  True";

PyObject *String_like_utf8_wordbreaks(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                      PyObject *kwnames) {
    return Utf8Boundaries_make_(Utf8WordbreaksType, "utf8_wordbreaks", sz_utf8_wordbreaks_best, self, args,
                                positional_args_count, kwnames);
}

static char const doc_Utf8Wordbreaks[] =                                     //
    "Utf8Wordbreaks(string, ...)\n"                                          //
    "\n"                                                                     //
    "UTF-8 aware word boundary iterator per Unicode UAX-29 algorithm.\n"     //
    "Yields words, the text segments between consecutive word boundaries.\n" //
    "\n"                                                                     //
    "Created by:\n"                                                          //
    "  - String.utf8_wordbreaks()\n"                                         //
    "  - sz.utf8_wordbreaks()\n"                                             //
    "\n"                                                                     //
    "UAX-29 Word_Break rules implemented:\n"                                 //
    "  - WB3: CR x LF, no break\n"                                           //
    "  - WB4: Ignore Extend/Format/ZWJ\n"                                    //
    "  - WB5-WB13: Letter, number, punctuation rules\n"                      //
    "  - WB15-WB16: Regional Indicator pairs\n\n"                            //
    "\n"                                                                     //
    "Example:\n"                                                             //
    "  >>> len(list(sz.utf8_wordbreaks('Hi there'))) >= 2\n"                 //
    "  True";

PyTypeObject *Utf8WordbreaksType;

static PyType_Slot Utf8WordbreaksType_slots[] = {
    {Py_tp_dealloc, (void *)Utf8Boundaries_dealloc_},
    {Py_tp_doc, (void *)doc_Utf8Wordbreaks},
    {Py_tp_iter, (void *)Utf8Boundaries_iter_},
    {Py_tp_iternext, (void *)Utf8Boundaries_next_},
    {0, NULL},
};

PyType_Spec Utf8WordbreaksType_spec = {
    .name = "stringzilla.Utf8Wordbreaks",
    .basicsize = sizeof(Utf8Boundaries),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = Utf8WordbreaksType_slots,
};
