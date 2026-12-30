/**
 *  @file src/capabilities/neonsha.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c neonsha kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_NEON
#define STRINGZILLA_TARGET_NEON 0
#include "stringzilla/stringzilla.h" // `sz_sha256_state_init_neonsha`

#include "stringzilla/hash/neonsha.h" // `sz_sha256_state_init_neonsha`
