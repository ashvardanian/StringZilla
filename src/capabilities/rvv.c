/**
 *  @file src/capabilities/rvv.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c rvv kernels, defined once for the StringZilla library.
 */
#include "stringzilla/stringzilla.h" // `sz_equal_rvv`

#include "stringzilla/compare/rvv.h"           // `sz_equal_rvv`
#include "stringzilla/strings/rvv.h"           // `sz_strings_to_tape_rvv`
#include "stringzilla/hash/rvv.h"              // `sz_hash_rvv`
#include "stringzilla/find/rvv.h"              // `sz_find_rvv`
#include "stringzilla/sort/rvv.h"              // `sz_sort_order_rvv`
#include "stringzilla/levenshtein/rvv.h"       // `sz_levenshtein_engine_init_rvv`
#include "stringzilla/substrings/rvv.h"        // `sz_substrings_engine_init_rvv`
#include "stringzilla/subdocuments/rvv.h"      // `sz_subdocuments_engine_init_rvv`
#include "stringzilla/utf8_runes/rvv.h"        // `sz_utf8_count_rvv`
#include "stringzilla/utf8_tokens/rvv.h"       // `sz_utf8_newlines_rvv`
#include "stringzilla/utf8_wordbreaks/rvv.h"   // `sz_utf8_wordbreaks_rvv`
#include "stringzilla/utf8_uncased_fold/rvv.h" // `sz_utf8_uncased_fold_rvv`
#include "stringzilla/utf8_uncased/rvv.h"      // `sz_utf8_uncased_search_rvv`
#include "stringzilla/utf8_normalize/rvv.h"    // `sz_utf8_normalize_rvv`
