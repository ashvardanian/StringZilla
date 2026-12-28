/**
 *  @file src/capabilities/v128.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c v128 kernels, defined once for the StringZilla library.
 */
#include "stringzilla/stringzilla.h" // `sz_order_v128`

#include "stringzilla/compare/v128.h"           // `sz_order_v128`
#include "stringzilla/strings/v128.h"           // `sz_strings_to_tape_v128`
#include "stringzilla/hash/v128.h"              // `sz_hash_v128`
#include "stringzilla/cipher/v128.h"            // `sz_aes256_ctr_xor_v128`
#include "stringzilla/find/v128.h"              // `sz_find_v128`
#include "stringzilla/substrings/v128.h"        // `sz_substrings_engine_init_v128`
#include "stringzilla/subdocuments/v128.h"      // `sz_subdocuments_engine_init_v128`
#include "stringzilla/utf8_runes/v128.h"        // `sz_utf8_count_v128`
#include "stringzilla/utf8_tokens/v128.h"       // `sz_utf8_newlines_v128`
#include "stringzilla/utf8_wordbreaks/v128.h"   // `sz_utf8_wordbreaks_v128`
#include "stringzilla/utf8_uncased_fold/v128.h" // `sz_utf8_uncased_fold_v128`
#include "stringzilla/utf8_uncased/v128.h"      // `sz_utf8_uncased_search_v128`
#include "stringzilla/utf8_normalize/v128.h"    // `sz_utf8_normalize_v128`
