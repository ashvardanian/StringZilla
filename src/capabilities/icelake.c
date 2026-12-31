/**
 *  @file src/capabilities/icelake.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c icelake kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_SKYLAKE
#define STRINGZILLA_TARGET_SKYLAKE 0
#undef STRINGZILLA_TARGET_HASWELL
#define STRINGZILLA_TARGET_HASWELL 0
#undef STRINGZILLA_TARGET_WESTMERE
#define STRINGZILLA_TARGET_WESTMERE 0
#undef STRINGZILLA_TARGET_GOLDMONT
#define STRINGZILLA_TARGET_GOLDMONT 0
#include "stringzilla/stringzilla.h" // `sz_strings_to_tape_icelake`

#include "stringzilla/strings/icelake.h"           // `sz_strings_to_tape_icelake`
#include "stringzilla/hash/icelake.h"              // `sz_hash_icelake`
#include "stringzilla/cipher/icelake.h"            // `sz_aes256_ctr_xor_icelake`
#include "stringzilla/find/icelake.h"              // `sz_find_byteset_icelake`
#include "stringzilla/intersect/icelake.h"         // `sz_intersect_icelake`
#include "stringzilla/levenshtein/icelake.h"       // `sz_levenshtein_engine_init_icelake`
#include "stringzilla/substrings/icelake.h"        // `sz_substrings_engine_init_icelake`
#include "stringzilla/regex/icelake.h"             // `sz_regex_engine_init_icelake`
#include "stringzilla/subdocuments/icelake.h"      // `sz_subdocuments_engine_init_icelake`
#include "stringzilla/utf8_runes/icelake.h"        // `sz_utf8_count_icelake`
#include "stringzilla/utf8_tokens/icelake.h"       // `sz_utf8_newlines_icelake`
#include "stringzilla/utf8_wordbreaks/icelake.h"   // `sz_utf8_wordbreaks_icelake`
#include "stringzilla/utf8_graphemes/icelake.h"    // `sz_utf8_graphemes_icelake`
#include "stringzilla/utf8_sentences/icelake.h"    // `sz_utf8_sentences_icelake`
#include "stringzilla/utf8_linebreaks/icelake.h"   // `sz_utf8_linebreaks_icelake`
#include "stringzilla/utf8_uncased_fold/icelake.h" // `sz_utf8_uncased_fold_icelake`
#include "stringzilla/utf8_uncased/icelake.h"      // `sz_utf8_uncased_search_icelake`
#include "stringzilla/utf8_normalize/icelake.h"    // `sz_utf8_normalize_icelake`
