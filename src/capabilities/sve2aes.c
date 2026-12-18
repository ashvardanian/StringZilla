/**
 *  @file src/capabilities/sve2aes.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c sve2aes kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_NEON
#define STRINGZILLA_TARGET_NEON 0
#undef STRINGZILLA_TARGET_NEONAES
#define STRINGZILLA_TARGET_NEONAES 0
#include "stringzilla/stringzilla.h" // `sz_hash_sve2aes`

#include "stringzilla/hash/sve2aes.h"   // `sz_hash_sve2aes`
#include "stringzilla/cipher/sve2aes.h" // `sz_aes256_ctr_xor_sve2aes`
