/**
 *  @file src/capabilities/powervsx.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c powervsx kernels, defined once for the StringZilla library.
 */
#include "stringzilla/stringzilla.h" // `sz_equal_powervsx`

#include "stringzilla/compare/powervsx.h"           // `sz_equal_powervsx`
#include "stringzilla/strings/powervsx.h"           // `sz_strings_to_tape_powervsx`
#include "stringzilla/hash/powervsx.h"              // `sz_hash_powervsx`
#include "stringzilla/cipher/powervsx.h"            // `sz_aes256_ctr_xor_powervsx`
#include "stringzilla/find/powervsx.h"              // `sz_find_powervsx`
#include "stringzilla/levenshtein/powervsx.h"       // `sz_levenshtein_engine_init_powervsx`
#include "stringzilla/ngrams/powervsx.h"            // `sz_ngrams_engine_init_powervsx`
#include "stringzilla/substrings/powervsx.h"        // `sz_substrings_engine_init_powervsx`
#include "stringzilla/regex/powervsx.h"             // `sz_regex_engine_init_powervsx`
#include "stringzilla/subdocuments/powervsx.h"      // `sz_subdocuments_engine_init_powervsx`
#include "stringzilla/utf8_runes/powervsx.h"        // `sz_utf8_count_powervsx`
#include "stringzilla/utf8_tokens/powervsx.h"       // `sz_utf8_newlines_powervsx`
#include "stringzilla/utf8_wordbreaks/powervsx.h"   // `sz_utf8_wordbreaks_powervsx`
#include "stringzilla/utf8_uncased_fold/powervsx.h" // `sz_utf8_uncased_fold_powervsx`
#include "stringzilla/utf8_uncased/powervsx.h"      // `sz_utf8_uncased_search_powervsx`
#include "stringzilla/utf8_normalize/powervsx.h"    // `sz_utf8_normalize_powervsx`
