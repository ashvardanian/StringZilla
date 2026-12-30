/**
 *  @file src/capabilities/goldmont.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c goldmont kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_WESTMERE
#define STRINGZILLA_TARGET_WESTMERE 0
#include "stringzilla/stringzilla.h" // `sz_sha256_state_init_goldmont`

#include "stringzilla/hash/goldmont.h" // `sz_sha256_state_init_goldmont`
