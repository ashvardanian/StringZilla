/**
 *  @file c/stringzilla/stringzilla.h
 *  @author Ash Vardanian
 *  @date August 14, 2020
 *  @brief StringZilla is a collection of advanced string algorithms, designed for Big Data.
 *
 *  It is generally faster than LibC, and has a broader and cleaner interface for safer
 *  @b length-bounded strings. On modern CPUs it uses AVX2, AVX-512, NEON, SVE, SVE2, WebAssembly,
 *  RISC-V, LoongArch and Power @b SIMD, with a SWAR fallback for older CPUs. On NVIDIA, AMD and
 *  Apple GPUs it also provides @b CUDA, @b ROCm and @b Metal kernels for bulk processing.
 *
 *  @see StringZilla docs: https://github.com/ashvardanian/StringZilla/blob/main/README.md
 *  @see LibC string docs: https://pubs.opengroup.org/onlinepubs/009695399/basedefs/string.h.html
 *
 *  @section sz_introduction Introduction
 *
 *  StringZilla is multi-language project designed for high-throughput string processing,
 *  differentiating the low-level "embeddable" mostly-C core implementation, containing:
 *
 *  - @c capabilities.h - capability bits, kernel kinds and signatures, the pick of a kernel, and
 *    CPU and GPU detection.
 *  - @c types.h - integers, runes, views, tapes, allocators, engines and the statuses of every
 *    call.
 *  - @c memory.h - unified, device and pinned allocators, and copies queued on a stream.
 *  - @c compare.h - byte-level comparison functions.
 *  - @c strings.h - conversions and byte transforms over strings and tapes, on a CPU or GPU.
 *  - @c hash.h - hash functions and checksum algorithms, with batches of SHA-256 on a CPU or GPU.
 *  - @c cipher.h - AES-256 encryption in counter and Galois/counter modes.
 *  - @c find.h - searching for substrings and byte sets.
 *  - @c sort.h - single-threaded sorting algorithms.
 *  - @c intersect.h - intersections of unordered string sets.
 *  - @c levenshtein.h - edit distances between batches of queries and candidates, on a CPU or GPU.
 *  - @c ngrams.h - N-gram overlaps and one-permutation MinHash sketches, on a CPU or GPU.
 *  - @c substrings.h - multi-pattern search over a compiled vocabulary, on a CPU or GPU.
 *  - @c regex.h - leftmost-first regular expression search over a compiled vocabulary of patterns,
 *    on a CPU or GPU.
 *  - @c subdocuments.h - JSONPath and XPath extraction over batches of JSON or XML documents, on a
 *    CPU or GPU.
 *  - @c utf8_runes.h - UTF-8 validation, rune counts, seeks and decoding.
 *  - @c utf8_tokens.h - newlines, whitespace and delimiters in UTF-8.
 *  - @c utf8_wordbreaks.h, @c utf8_graphemes.h, @c utf8_sentences.h, @c utf8_linebreaks.h - Unicode
 *    segmentation.
 *  - @c utf8_normalize.h - Unicode normalization forms, on a CPU or GPU.
 *  - @c utf8_uncased_fold.h - Unicode case folding, on a CPU or GPU.
 *  - @c utf8_uncased.h - case-insensitive search and comparison.
 *  - @c small_string.h - "Small String Optimization" in C 99.
 *  - @c stringzilla.h - umbrella header for the core C API.
 *  - @c stringzilla.hpp - umbrella header for the core C++ API.
 *
 *  @section sz_scheduling CPU and GPU Scheduling
 *
 *  A CPU call runs on the calling thread over the range or batch it is given, and a GPU call
 *  schedules its whole device inside the call; the SDKs and callers decide how to split work
 *  across CPU threads.
 *
 *  @section sz_compilation_settings Compilation Settings
 *
 *  Consider overriding the following macros to customize the library:
 *
 *  - @c STRINGZILLA_DEBUG=0 - whether to enable debug assertions and logging.
 *  - @c STRINGZILLA_WITH_LIBC=1 - whether to include the standard C library headers.
 *  - @c STRINGZILLA_HEADER_ONLY=0 - whether to inline every kernel instead of linking the library,
 *    whose dispatch points then report @c sz_missing_library_k.
 *  - @c STRINGZILLA_ALLOW_MISALIGNED_LOADS=0 - whether to use misaligned loads where supported.
 *  - @c STRINGZILLA_MULTIVERSIONED=1 - whether dispatch points keep every compiled kernel, or the
 *    best alone.
 *  - <tt>STRINGZILLA_FAMILY_*=1</tt> - whether to compile a family, whose dispatch points otherwise
 *    report @c sz_unsupported_k.
 *
 *  Performance tuning:
 *
 *  - @c STRINGZILLA_SWAR_THRESHOLD=24 - length from which SWAR replaces serial byte-level loops.
 *  - @c STRINGZILLA_DEFAULT_ALIGNMENT=? - default alignment and allocation-size heuristics.
 *
 *  Each generation of CPUs and SIMD capabilities has its kernels under one of the following macros,
 *  defaulting to what the compiler's flags enable; 0 drops them, and 1 without those flags only
 *  declares the kernels a linked library defines:
 *
 *  - @c STRINGZILLA_TARGET_WESTMERE=? - whether to use SSE4.2 and AES-NI instructions on x86_64.
 *  - @c STRINGZILLA_TARGET_GOLDMONT=? - whether to use SHA-NI instructions on x86_64.
 *  - @c STRINGZILLA_TARGET_HASWELL=? - whether to use AVX2 instructions on x86_64.
 *  - @c STRINGZILLA_TARGET_SKYLAKE=? - whether to use AVX-512 instructions on x86_64.
 *  - @c STRINGZILLA_TARGET_ICELAKE=? - whether to use AVX-512 VBMI and wider AES instructions on
 *    x86_64.
 *  - @c STRINGZILLA_TARGET_NEON=? - whether to use NEON instructions on Arm.
 *  - @c STRINGZILLA_TARGET_NEONAES=? - whether to use NEON AES instructions on Arm.
 *  - @c STRINGZILLA_TARGET_NEONSHA=? - whether to use NEON SHA-2 instructions on Arm.
 *  - @c STRINGZILLA_TARGET_SVE=? - whether to use SVE instructions on Arm.
 *  - @c STRINGZILLA_TARGET_SVE2=? - whether to use SVE2 instructions on Arm.
 *  - @c STRINGZILLA_TARGET_SVE2AES=? - whether to use SVE2 AES instructions on Arm.
 *  - @c STRINGZILLA_TARGET_V128=? - whether to use WebAssembly SIMD128 instructions.
 *  - @c STRINGZILLA_TARGET_V128RELAXED=? - whether to use WebAssembly relaxed-SIMD instructions.
 *  - @c STRINGZILLA_TARGET_RVV=? - whether to use RISC-V Vector (RVV 1.0) instructions.
 *  - @c STRINGZILLA_TARGET_RVVCRYPTO=? - whether to use RISC-V Vector Crypto instructions.
 *  - @c STRINGZILLA_TARGET_LOONGSONASX=? - whether to use LoongArch LASX instructions.
 *  - @c STRINGZILLA_TARGET_POWERVSX=? - whether to use IBM Power VSX instructions.
 *  - @c STRINGZILLA_TARGET_CUDA=?, @c STRINGZILLA_TARGET_ROCM=?, @c STRINGZILLA_TARGET_METAL=? -
 *    whether to define the GPU kernels of a vendor, on by default wherever that vendor's compiler
 *    or runtime is.
 *  - @c STRINGZILLA_TARGET_AMPERE=0, @c STRINGZILLA_TARGET_HOPPER=0,
 *    @c STRINGZILLA_TARGET_BLACKWELL=0, @c STRINGZILLA_TARGET_CDNA3=0,
 *    @c STRINGZILLA_TARGET_CDNA4=0, @c STRINGZILLA_TARGET_CDNA5=0 - whether to define the kernels
 *    of one GPU generation, which the build raises for the codes that run them.
 */
#ifndef STRINGZILLA_H_
#define STRINGZILLA_H_

#include "stringzilla/types.h"        // `sz_size_t`, `sz_bool_t`, `sz_ordering_t`, `STRINGZILLA_VERSION_MAJOR`
#include "stringzilla/capabilities.h" // `sz_capability_t`, `sz_capabilities_enabled_cpu`, `sz_capabilities_name`
#include "stringzilla/memory.h"       // `sz_allocator_init_unified_best`, `sz_memory_copy_best`
#include "stringzilla/compare.h"      // `sz_equal_best`, `sz_order_best`
#include "stringzilla/strings.h"      // `sz_strings_to_tape_best`, `sz_strings_escape_best`
#include "stringzilla/hash.h"         // `sz_bytesum_best`, `sz_hash_best`, `sz_hash_state_init_best`
#include "stringzilla/cipher.h"       // `sz_aes256_key_init_best`, `sz_aes256_ctr_xor_best`
#include "stringzilla/find.h"         // `sz_find_best`, `sz_find_byteset_best`, `sz_rfind_best`

#include "stringzilla/sort.h"         // `sz_sort_order_best`, `sz_sort_uncased_order_best`
#include "stringzilla/intersect.h"    // `sz_intersect_best`
#include "stringzilla/levenshtein.h"  // `sz_levenshtein_engine_init`, `sz_levenshtein_distances`
#include "stringzilla/ngrams.h"       // `sz_ngrams_engine_init`, `sz_ngrams_overlaps`, `sz_ngrams_sketches`
#include "stringzilla/substrings.h"   // `sz_substrings_engine_init`, `sz_substrings_search`
#include "stringzilla/regex.h"        // `sz_regex_engine_init`, `sz_regex_search`
#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_init`, `sz_subdocuments_search`

#include "stringzilla/utf8_runes.h"        // `sz_utf8_count_best`, `sz_utf8_seek_best`, `sz_utf8_decode_best`
#include "stringzilla/utf8_tokens.h"       // `sz_utf8_{newlines,whitespaces,delimiters}_best`
#include "stringzilla/utf8_wordbreaks.h"   // `sz_utf8_wordbreaks_best`, `sz_rune_word_break_property`
#include "stringzilla/utf8_graphemes.h"    // `sz_utf8_graphemes_best`
#include "stringzilla/utf8_sentences.h"    // `sz_utf8_sentences_best`
#include "stringzilla/utf8_linebreaks.h"   // `sz_utf8_linebreaks_best`
#include "stringzilla/utf8_uncased_fold.h" // `sz_utf8_uncased_fold_best`
#include "stringzilla/utf8_uncased.h"      // `sz_utf8_uncased_{search,order}_best`, `sz_utf8_find_cased_best`
#include "stringzilla/utf8_normalize.h"    // `sz_utf8_normalize_best`, `sz_utf8_find_denormalized_best`

#ifdef __cplusplus
extern "C" {
#endif

STRINGZILLA_API int sz_version_major(void);
STRINGZILLA_API int sz_version_minor(void);
STRINGZILLA_API int sz_version_patch(void);

#if STRINGZILLA_HEADER_ONLY
STRINGZILLA_API int sz_version_major(void) { return STRINGZILLA_VERSION_MAJOR; }
STRINGZILLA_API int sz_version_minor(void) { return STRINGZILLA_VERSION_MINOR; }
STRINGZILLA_API int sz_version_patch(void) { return STRINGZILLA_VERSION_PATCH; }
#endif // STRINGZILLA_HEADER_ONLY

#ifdef __cplusplus
}
#endif // __cplusplus

#endif // STRINGZILLA_H_
