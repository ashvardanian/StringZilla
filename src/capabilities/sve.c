/**
 *  @file src/capabilities/sve.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c sve kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_NEON
#define STRINGZILLA_TARGET_NEON 0
#include "stringzilla/stringzilla.h" // `sz_equal_sve`

#include "stringzilla/compare/sve.h"        // `sz_equal_sve`
#include "stringzilla/strings/sve.h"        // `sz_strings_to_tape_sve`
#include "stringzilla/hash/sve.h"           // `sz_bytesum_sve`
#include "stringzilla/find/sve.h"           // `sz_find_sve`
#include "stringzilla/sort/sve.h"           // `sz_sort_order_sve`
#include "stringzilla/utf8_normalize/sve.h" // `sz_utf8_normalize_sve`
