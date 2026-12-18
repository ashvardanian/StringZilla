/**
 *  @file src/capabilities/neonaes.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c neonaes kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_NEON
#define STRINGZILLA_TARGET_NEON 0
#include "stringzilla/stringzilla.h" // `sz_hash_neonaes`

#include "stringzilla/hash/neonaes.h"      // `sz_hash_neonaes`
#include "stringzilla/cipher/neonaes.h"    // `sz_aes256_ctr_xor_neonaes`
#include "stringzilla/intersect/neonaes.h" // `sz_intersect_neonaes`
