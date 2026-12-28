/**
 *  @file src/capabilities/serial.c
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Every family's @c serial kernels, defined once for the StringZilla library.
 */
#undef STRINGZILLA_TARGET_SERIAL
#define STRINGZILLA_TARGET_SERIAL 1
#include "stringzilla/stringzilla.h" // `sz_equal_serial`

#include "stringzilla/compare/serial.h"           // `sz_equal_serial`
#include "stringzilla/strings/serial.h"           // `sz_strings_to_tape_serial`
#include "stringzilla/hash/serial.h"              // `sz_hash_serial`
#include "stringzilla/cipher/serial.h"            // `sz_aes256_ctr_xor_serial`
#include "stringzilla/find/serial.h"              // `sz_find_serial`
#include "stringzilla/sort/serial.h"              // `sz_sort_order_serial`
#include "stringzilla/intersect/serial.h"         // `sz_intersect_serial`
#include "stringzilla/levenshtein/serial.h"       // `sz_levenshtein_engine_init_serial`
#include "stringzilla/ngrams/serial.h"            // `sz_ngrams_engine_init_serial`
#include "stringzilla/substrings/serial.h"        // `sz_substrings_engine_init_serial`
#include "stringzilla/regex/serial.h"             // `sz_regex_engine_init_serial`
#include "stringzilla/subdocuments/serial.h"      // `sz_subdocuments_engine_init_serial`
#include "stringzilla/utf8_runes/serial.h"        // `sz_utf8_count_serial`
#include "stringzilla/utf8_tokens/serial.h"       // `sz_utf8_newlines_serial`
#include "stringzilla/utf8_wordbreaks/serial.h"   // `sz_utf8_wordbreaks_serial`
#include "stringzilla/utf8_graphemes/serial.h"    // `sz_utf8_graphemes_serial`
#include "stringzilla/utf8_sentences/serial.h"    // `sz_utf8_sentences_serial`
#include "stringzilla/utf8_linebreaks/serial.h"   // `sz_utf8_linebreaks_serial`
#include "stringzilla/utf8_uncased_fold/serial.h" // `sz_utf8_uncased_fold_serial`
#include "stringzilla/utf8_uncased/serial.h"      // `sz_utf8_uncased_needle_init_serial`
#include "stringzilla/utf8_normalize/serial.h"    // `sz_utf8_normalize_serial`
