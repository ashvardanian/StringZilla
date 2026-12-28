/**
 *  @file src/capabilities/v128relaxed.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c v128relaxed kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_V128
#define STRINGZILLA_TARGET_V128 0
#include "stringzilla/stringzilla.h" // `sz_order_v128relaxed`

#include "stringzilla/compare/v128relaxed.h"        // `sz_order_v128relaxed`
#include "stringzilla/strings/v128relaxed.h"        // `sz_strings_to_tape_v128relaxed`
#include "stringzilla/hash/v128relaxed.h"           // `sz_hash_v128relaxed`
#include "stringzilla/cipher/v128relaxed.h"         // `sz_aes256_ctr_xor_v128relaxed`
#include "stringzilla/find/v128relaxed.h"           // `sz_find_v128relaxed`
#include "stringzilla/utf8_runes/v128relaxed.h"     // `sz_utf8_count_v128relaxed`
#include "stringzilla/utf8_normalize/v128relaxed.h" // `sz_utf8_normalize_v128relaxed`
