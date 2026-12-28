/**
 *  @file src/capabilities/neon.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c neon kernels, defined once for the StringZilla library.
 */
#include "stringzilla/stringzilla.h" // `sz_order_neon`

#include "stringzilla/compare/neon.h"           // `sz_order_neon`
#include "stringzilla/strings/neon.h"           // `sz_strings_to_tape_neon`
#include "stringzilla/hash/neon.h"              // `sz_bytesum_neon`
#include "stringzilla/find/neon.h"              // `sz_find_neon`
#include "stringzilla/sort/neon.h"              // `sz_sort_order_neon`
#include "stringzilla/levenshtein/neon.h"       // `sz_levenshtein_engine_init_neon`
#include "stringzilla/ngrams/neon.h"            // `sz_ngrams_engine_init_neon`
#include "stringzilla/substrings/neon.h"        // `sz_substrings_engine_init_neon`
#include "stringzilla/regex/neon.h"             // `sz_regex_engine_init_neon`
#include "stringzilla/subdocuments/neon.h"      // `sz_subdocuments_engine_init_neon`
#include "stringzilla/utf8_runes/neon.h"        // `sz_utf8_count_neon`
#include "stringzilla/utf8_tokens/neon.h"       // `sz_utf8_newlines_neon`
#include "stringzilla/utf8_wordbreaks/neon.h"   // `sz_utf8_wordbreaks_neon`
#include "stringzilla/utf8_graphemes/neon.h"    // `sz_utf8_graphemes_neon`
#include "stringzilla/utf8_sentences/neon.h"    // `sz_utf8_sentences_neon`
#include "stringzilla/utf8_linebreaks/neon.h"   // `sz_utf8_linebreaks_neon`
#include "stringzilla/utf8_uncased_fold/neon.h" // `sz_utf8_uncased_fold_neon`
#include "stringzilla/utf8_uncased/neon.h"      // `sz_utf8_uncased_search_neon`
#include "stringzilla/utf8_normalize/neon.h"    // `sz_utf8_normalize_neon`
