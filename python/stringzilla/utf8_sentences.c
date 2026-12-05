/**
 *  @file python/stringzilla/utf8_sentences.c
 *  @author Ash Vardanian
 *  @date June 20, 2026
 *  @brief UAX-29 sentence segmentation of UTF-8 text.
 */
#include "stringzilla.h"

char const doc_utf8_sentences[] =                                                                        //
    "utf8_sentences(string, /, *, capabilities=None)\n"                                                  //
    "\n"                                                                                                 //
    "Return an iterator yielding sentences per Unicode UAX-29 sentence boundary rules.\n"                //
    "UAX-29 compliant and Unicode-script aware, unlike naive period splitting.\n"                        //
    "\n"                                                                                                 //
    "Args:\n"                                                                                            //
    "    string: The input UTF-8 string to split into sentences.\n"                                      //
    "    capabilities (Capability, optional): Capabilities to run, by default the CPU's enabled ones.\n" //
    "\n"                                                                                                 //
    "Returns:\n"                                                                                         //
    "    Iterator yielding String objects for each sentence.\n\n"                                        //
    "\n"                                                                                                 //
    "Example:\n"                                                                                         //
    "  >>> # Stream UAX-29 sentences lazily:\n"                                                          //
    "  >>> len(list(sz.utf8_sentences('Hi. Bye.'))) >= 2\n"                                              //
    "  True";

PyObject *String_like_utf8_sentences(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                     PyObject *kwnames) {
    return Utf8Boundaries_make_(Utf8SentencesType, "utf8_sentences", sz_utf8_sentences_best, self, args,
                                positional_args_count, kwnames);
}

static char const doc_Utf8Sentences[] =                                              //
    "Utf8Sentences(string, ...)\n"                                                   //
    "\n"                                                                             //
    "UTF-8 aware sentence boundary iterator per Unicode UAX-29 algorithm.\n"         //
    "Yields sentences, the text segments between consecutive sentence boundaries.\n" //
    "\n"                                                                             //
    "Created by:\n"                                                                  //
    "  - String.utf8_sentences()\n"                                                  //
    "  - sz.utf8_sentences()\n"                                                      //
    "\n"                                                                             //
    "UAX-29 Sentence_Break rules implemented:\n"                                     //
    "  - SB3: CR x LF, no break\n"                                                   //
    "  - SB4: ParaSep breaks\n"                                                      //
    "  - SB6-SB8: ATerm/STerm sentence-final sequences\n"                            //
    "  - SB9-SB11: Close/Sp/ParaSep continuations\n"                                 //
    "  - SB998: Otherwise no break\n\n"                                              //
    "\n"                                                                             //
    "Example:\n"                                                                     //
    "  >>> len(list(sz.utf8_sentences('Hi. Bye.'))) >= 2\n"                          //
    "  True";

PyTypeObject *Utf8SentencesType;

static PyType_Slot Utf8SentencesType_slots[] = {
    {Py_tp_dealloc, (void *)Utf8Boundaries_dealloc_},
    {Py_tp_doc, (void *)doc_Utf8Sentences},
    {Py_tp_iter, (void *)Utf8Boundaries_iter_},
    {Py_tp_iternext, (void *)Utf8Boundaries_next_},
    {0, NULL},
};

PyType_Spec Utf8SentencesType_spec = {
    .name = "stringzilla.Utf8Sentences",
    .basicsize = sizeof(Utf8Boundaries),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = Utf8SentencesType_slots,
};
