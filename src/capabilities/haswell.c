/**
 *  @file src/capabilities/haswell.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c haswell kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_WESTMERE
#define STRINGZILLA_TARGET_WESTMERE 0
#include "stringzilla/stringzilla.h" // `sz_order_haswell`

#include "stringzilla/compare/haswell.h"           // `sz_order_haswell`
#include "stringzilla/strings/haswell.h"           // `sz_strings_to_tape_haswell`
#include "stringzilla/hash/haswell.h"              // `sz_bytesum_haswell`
#include "stringzilla/find/haswell.h"              // `sz_find_haswell`
#include "stringzilla/sort/haswell.h"              // `sz_sort_order_haswell`
#include "stringzilla/levenshtein/haswell.h"       // `sz_levenshtein_engine_init_haswell`
#include "stringzilla/ngrams/haswell.h"            // `sz_ngrams_engine_init_haswell`
#include "stringzilla/substrings/haswell.h"        // `sz_substrings_engine_init_haswell`
#include "stringzilla/regex/haswell.h"             // `sz_regex_engine_init_haswell`
#include "stringzilla/subdocuments/haswell.h"      // `sz_subdocuments_engine_init_haswell`
#include "stringzilla/utf8_runes/haswell.h"        // `sz_utf8_count_haswell`
#include "stringzilla/utf8_tokens/haswell.h"       // `sz_utf8_newlines_haswell`
#include "stringzilla/utf8_wordbreaks/haswell.h"   // `sz_utf8_wordbreaks_haswell`
#include "stringzilla/utf8_graphemes/haswell.h"    // `sz_utf8_graphemes_haswell`
#include "stringzilla/utf8_sentences/haswell.h"    // `sz_utf8_sentences_haswell`
#include "stringzilla/utf8_linebreaks/haswell.h"   // `sz_utf8_linebreaks_haswell`
#include "stringzilla/utf8_uncased_fold/haswell.h" // `sz_utf8_uncased_fold_haswell`
#include "stringzilla/utf8_uncased/haswell.h"      // `sz_utf8_uncased_search_haswell`
#include "stringzilla/utf8_normalize/haswell.h"    // `sz_utf8_normalize_haswell`
