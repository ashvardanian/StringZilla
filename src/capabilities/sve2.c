/**
 *  @file src/capabilities/sve2.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c sve2 kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_NEON
#define STRINGZILLA_TARGET_NEON 0
#undef STRINGZILLA_TARGET_SVE
#define STRINGZILLA_TARGET_SVE 0
#include "stringzilla/stringzilla.h" // `sz_bytesum_sve2`

#include "stringzilla/hash/sve2.h"              // `sz_bytesum_sve2`
#include "stringzilla/find/sve2.h"              // `sz_find_byteset_sve2`
#include "stringzilla/substrings/sve2.h"        // `sz_substrings_engine_init_sve2`
#include "stringzilla/subdocuments/sve2.h"      // `sz_subdocuments_engine_init_sve2`
#include "stringzilla/utf8_runes/sve2.h"        // `sz_utf8_count_sve2`
#include "stringzilla/utf8_tokens/sve2.h"       // `sz_utf8_newlines_sve2`
#include "stringzilla/utf8_wordbreaks/sve2.h"   // `sz_utf8_wordbreaks_sve2`
#include "stringzilla/utf8_graphemes/sve2.h"    // `sz_utf8_graphemes_sve2`
#include "stringzilla/utf8_sentences/sve2.h"    // `sz_utf8_sentences_sve2`
#include "stringzilla/utf8_linebreaks/sve2.h"   // `sz_utf8_linebreaks_sve2`
#include "stringzilla/utf8_uncased_fold/sve2.h" // `sz_utf8_uncased_fold_sve2`
#include "stringzilla/utf8_uncased/sve2.h"      // `sz_utf8_uncased_search_sve2`
#include "stringzilla/utf8_normalize/sve2.h"    // `sz_utf8_normalize_sve2`
