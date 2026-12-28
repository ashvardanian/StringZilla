/**
 *  @file src/capabilities/skylake.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c skylake kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_HASWELL
#define STRINGZILLA_TARGET_HASWELL 0
#undef STRINGZILLA_TARGET_WESTMERE
#define STRINGZILLA_TARGET_WESTMERE 0
#include "stringzilla/stringzilla.h" // `sz_order_skylake`

#include "stringzilla/compare/skylake.h"        // `sz_order_skylake`
#include "stringzilla/hash/skylake.h"           // `sz_hash_skylake`
#include "stringzilla/find/skylake.h"           // `sz_find_skylake`
#include "stringzilla/sort/skylake.h"           // `sz_sort_order_skylake`
#include "stringzilla/levenshtein/skylake.h"    // `sz_levenshtein_engine_init_skylake`
#include "stringzilla/ngrams/skylake.h"         // `sz_ngrams_engine_init_skylake`
#include "stringzilla/utf8_normalize/skylake.h" // `sz_utf8_normalize_skylake`
