/**
 *  @file src/capabilities/westmere.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c westmere kernels, defined once for the StringZilla library.
 */
#include "stringzilla/stringzilla.h" // `sz_order_westmere`

#include "stringzilla/compare/westmere.h"   // `sz_order_westmere`
#include "stringzilla/hash/westmere.h"      // `sz_hash_westmere`
#include "stringzilla/cipher/westmere.h"    // `sz_aes256_ctr_xor_westmere`
#include "stringzilla/find/westmere.h"      // `sz_find_westmere`
#include "stringzilla/intersect/westmere.h" // `sz_intersect_westmere`
