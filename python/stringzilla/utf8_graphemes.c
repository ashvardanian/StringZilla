/**
 *  @file python/stringzilla/utf8_graphemes.c
 *  @author Ash Vardanian
 *  @date June 20, 2026
 *  @brief UAX-29 grapheme cluster segmentation of UTF-8 text.
 */
#include "stringzilla.h"

char const doc_utf8_graphemes[] =                                                                        //
    "utf8_graphemes(string, /, *, capabilities=None)\n"                                                  //
    "\n"                                                                                                 //
    "Return an iterator yielding grapheme clusters per Unicode UAX-29 rules.\n"                          //
    "A grapheme cluster is a user-perceived character (e.g. a base plus combining\n"                     //
    "marks, or an emoji ZWJ sequence) and may span several code points.\n"                               //
    "\n"                                                                                                 //
    "Args:\n"                                                                                            //
    "    string: The input UTF-8 string to split into grapheme clusters.\n"                              //
    "    capabilities (Capability, optional): Capabilities to run, by default the CPU's enabled ones.\n" //
    "\n"                                                                                                 //
    "Returns:\n"                                                                                         //
    "    Iterator yielding String objects for each grapheme cluster.\n\n"                                //
    "\n"                                                                                                 //
    "Example:\n"                                                                                         //
    "  >>> # Stream UAX-29 grapheme clusters lazily:\n"                                                  //
    "  >>> [str(g) for g in sz.utf8_graphemes('abc')]\n"                                                 //
    "  ['a', 'b', 'c']";

PyObject *String_like_utf8_graphemes(PyObject *self, PyObject *const *args, Py_ssize_t positional_args_count,
                                     PyObject *kwnames) {
    return Utf8Boundaries_make_(Utf8GraphemesType, "utf8_graphemes", sz_utf8_graphemes_best, self, args,
                                positional_args_count, kwnames);
}

static char const doc_Utf8Graphemes[] =                                              //
    "Utf8Graphemes(string, ...)\n"                                                   //
    "\n"                                                                             //
    "UTF-8 aware grapheme cluster boundary iterator per Unicode UAX-29 algorithm.\n" //
    "Yields grapheme clusters, the user-perceived characters.\n"                     //
    "\n"                                                                             //
    "Created by:\n"                                                                  //
    "  - String.utf8_graphemes()\n"                                                  //
    "  - sz.utf8_graphemes()\n"                                                      //
    "\n"                                                                             //
    "UAX-29 Grapheme_Cluster_Break rules implemented:\n"                             //
    "  - GB3: CR x LF, no break\n"                                                   //
    "  - GB4-GB5: Control/CR/LF breaks\n"                                            //
    "  - GB6-GB8: Hangul syllable sequences\n"                                       //
    "  - GB9-GB9c: Extend/ZWJ/SpacingMark, Indic conjuncts\n"                        //
    "  - GB11-GB12: Emoji ZWJ and Regional Indicator pairs\n\n"                      //
    "\n"                                                                             //
    "Example:\n"                                                                     //
    "  >>> len(list(sz.utf8_graphemes('abc'))) == 3\n"                               //
    "  True";

PyTypeObject *Utf8GraphemesType;

static PyType_Slot Utf8GraphemesType_slots[] = {
    {Py_tp_dealloc, (void *)Utf8Boundaries_dealloc_},
    {Py_tp_doc, (void *)doc_Utf8Graphemes},
    {Py_tp_iter, (void *)Utf8Boundaries_iter_},
    {Py_tp_iternext, (void *)Utf8Boundaries_next_},
    {0, NULL},
};

PyType_Spec Utf8GraphemesType_spec = {
    .name = "stringzilla.Utf8Graphemes",
    .basicsize = sizeof(Utf8Boundaries),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = Utf8GraphemesType_slots,
};
