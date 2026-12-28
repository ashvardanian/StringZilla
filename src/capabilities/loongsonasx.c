/**
 *  @file src/capabilities/loongsonasx.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c loongsonasx kernels, defined once for the StringZilla library.
 */
#include "stringzilla/stringzilla.h" // `sz_order_loongsonasx`

#include "stringzilla/compare/loongsonasx.h"           // `sz_order_loongsonasx`
#include "stringzilla/strings/loongsonasx.h"           // `sz_strings_to_tape_loongsonasx`
#include "stringzilla/hash/loongsonasx.h"              // `sz_hash_loongsonasx`
#include "stringzilla/find/loongsonasx.h"              // `sz_find_loongsonasx`
#include "stringzilla/substrings/loongsonasx.h"        // `sz_substrings_engine_init_loongsonasx`
#include "stringzilla/subdocuments/loongsonasx.h"      // `sz_subdocuments_engine_init_loongsonasx`
#include "stringzilla/utf8_runes/loongsonasx.h"        // `sz_utf8_decode_loongsonasx`
#include "stringzilla/utf8_tokens/loongsonasx.h"       // `sz_utf8_newlines_loongsonasx`
#include "stringzilla/utf8_wordbreaks/loongsonasx.h"   // `sz_utf8_wordbreaks_loongsonasx`
#include "stringzilla/utf8_uncased_fold/loongsonasx.h" // `sz_utf8_uncased_fold_loongsonasx`
#include "stringzilla/utf8_uncased/loongsonasx.h"      // `sz_utf8_uncased_search_loongsonasx`
#include "stringzilla/utf8_normalize/loongsonasx.h"    // `sz_utf8_normalize_loongsonasx`
