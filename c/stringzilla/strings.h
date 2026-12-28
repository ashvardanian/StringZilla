/**
 *  @file c/stringzilla/strings.h
 *  @author Ash Vardanian
 *  @date October 7, 2023
 *  @brief Hardware-accelerated conversions and byte transforms over strings and their collections.
 *
 *  Every collection operation reads a @c sz_strings_view_t in any of its three layouts, optionally
 *  reordered or sampled through indices, or one text, and writes NUL-padded rows, one buffer, or a
 *  @c sz_strings_span_t tape:
 *
 *  - @c sz_strings_to_tape_best - gathers strings into the caller's tape, sized by its own query.
 *  - @c sz_strings_to_rows_best - writes strings into NUL-padded rows, truncating longer ones.
 *  - @c sz_strings_escape_best - escapes strings for JSON, CSV, hex, HTML, URLs or terminals.
 *  - @c sz_strings_unescape_best - reverses that escaping, naming the first malformed string.
 *  - @c sz_strings_lookup_best - maps every byte through a 256-entry Look-Up Table @b (LUT).
 *  - @c sz_strings_normalize_best - brings strings into a Unicode form, NFKC_Casefold included.
 *  - @c sz_strings_split_best - splits a text at the bytes of a set into a tape of its parts.
 *  - @c sz_strings_split_lines_best - splits a text at Unicode line breaks into a tape of lines.
 *  - @c sz_strings_join_best - joins columns of strings into one buffer, framing every row.
 *
 *  Unlike many other libraries focusing on trivial SIMD transformations, like converting lowercase
 *  to uppercase, StringZilla generalizes those to basic lookup table transforms. For typical ASCII
 *  conversions, you can use the following @b LUT initialization functions:
 *
 *  - @c sz_strings_lookup_init_lower for transforms like @c tolower
 *  - @c sz_strings_lookup_init_upper for transforms like @c toupper
 *  - @c sz_strings_lookup_init_ascii for transforms like @c isascii
 */
#ifndef STRINGZILLA_STRINGS_H_
#define STRINGZILLA_STRINGS_H_

#include "stringzilla/types.h"        // `sz_size_t`
#include "stringzilla/capabilities.h" // `sz_kernel_kind_t`, `sz_kernel_punned_t`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Core API

/**
 *  @brief The payload that always suffices, and the workspace a call needs, to write up to @p count
 *      strings of @p bytes together into a tape, from those sizes alone.
 *
 *  Every tape-writing verb has its own query, as its bound follows its options: the gathered bytes
 *  for @c sz_strings_to_tape_best and @c sz_strings_lookup_best, at most the input for
 *  @c sz_strings_unescape_best, a factor per @c sz_escape_kind_t for @c sz_strings_escape_best,
 *  and @c sz_utf8_normalize_target_capacity for @c sz_strings_normalize_best.
 *
 *  @param[in] count The most strings one call will write.
 *  @param[in] bytes The most input bytes they will span together.
 *  @param[out] payload_capacity The payload bytes that always suffice, saturating at
 *      @c STRINGZILLA_SIZE_MAX; a caller knowing better may pass fewer.
 *  @param[out] workspace The scratch to pass: none on the CPU, a scan of @p count lengths on a GPU.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream naming the device, which is never joined.
 *
 *  @note Reads no strings and never joins.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k No capability in @p capabilities has the verb.
 *  - @c sz_device_memory_mismatch_k A stream on the CPU, or one the device cannot use.
 */
STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_to_tape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_serial(sz_size_t count, sz_size_t bytes,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream);

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_to_tape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_cuda(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_to_tape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_rocm(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_to_tape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream);
#endif

/**
 *  @brief Gathers <tt>strings[order[i]]</tt>, or the first @p count strings without @p order, into a tape.
 *
 *  Reads any layout on the CPU, so it turns accessor-backed strings, slices and permutations into a
 *  tape that GPU kernels and Apache Arrow read directly, while GPUs gather tapes alone.
 *
 *  Every tape-writing verb fills blocks the caller owns, in the offsets width @p tape already
 *  names, and never allocates, so a device call only enqueues. The result is the tape of @p count
 *  strings in the first <tt>count + 1</tt> offsets, starting at zero. Every offset is written, as the
 *  bytes the strings before it need, so @c offsets[count] is the payload the whole output needs,
 *  saturating at @c UINT32_MAX in a tape of 32-bit offsets, while only the strings ending within
 *  the payload get their bytes. A payload of the verb's query bound always fits; a smaller one fits
 *  when @c offsets[count] is at most @c payload_bytes, and else is retried with that many bytes, as
 *  a tape past its payload is no tape of strings until then.
 *
 *  A short payload is no error, as an output whose shape fixes its size would be refused at entry:
 *  string verbs and queries produce lengths no caller can predict, so a tight first guess and one
 *  exact retry often cost less than the worst case of every byte.
 *
 *  The output may share no block with @p strings, on Metal no buffer even at disjoint ranges, as
 *  there an allocation is one buffer, but as @c sz_strings_lookup_best allows.
 *
 *  @param[in] strings The strings to gather, in any layout.
 *  @param[in] order Indices into @p strings, possibly repeated, or null for the first @p count.
 *  @param[in] count Number of strings to write.
 *  @param[in,out] tape The caller's blocks: @c count the strings its offsets hold, one less than
 *      its entries, and @c payload_bytes the bytes its payload holds; neither is replaced, and the
 *      span itself is never written.
 *  @param[in] workspace Scratch of the size the verb's query reports, on @c sz_default_alignment_k,
 *      device-reachable on a device and untouched until the call is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k Fewer offsets in @p tape than @p count strings take, a null
 *    offsets block, a null payload of nonzero bytes, a short @p workspace, or an output sharing a
 *    block with @p strings, all before anything is written.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, an accessor, or strings, an order, blocks or words
 *    the device cannot address.
 */
STRINGZILLA_API sz_status_t sz_strings_to_tape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                    sz_stream_t stream);

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_serial(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_haswell(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_neon(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_sve(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                           sz_size_t count, sz_strings_span_t const *tape,
                                                           void *workspace, sz_size_t workspace_bytes,
                                                           sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                           sz_size_t count, sz_strings_span_t const *tape,
                                                           void *workspace, sz_size_t workspace_bytes,
                                                           sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_to_tape_best */
STRINGZILLA_API sz_status_t sz_strings_to_tape_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
#endif

/**
 *  @brief Writes <tt>strings[order[i]]</tt>, or the first @p count strings, into NUL-padded rows.
 *  @param[in] strings The strings to write, in any layout.
 *  @param[in] order Indices into @p strings, possibly repeated, or null for the first @p count.
 *  @param[in] count Number of rows to write.
 *  @param[in] rows Room for @p count rows, each truncating a longer string at its width.
 *  @param[out] longest Length of the longest string, to retry with wider rows.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, an accessor, or strings, an order or rows in memory
 *    the device cannot address.
 */
STRINGZILLA_API sz_status_t sz_strings_to_rows_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_serial(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_strings_rows_t const *rows,
                                                      sz_size_t *longest, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_haswell(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_strings_rows_t const *rows,
                                                       sz_size_t *longest, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_strings_rows_t const *rows,
                                                       sz_size_t *longest, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_neon(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_sve(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                   sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                   sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                           sz_size_t count, sz_strings_rows_t const *rows,
                                                           sz_size_t *longest, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                           sz_size_t count, sz_strings_rows_t const *rows,
                                                           sz_size_t *longest, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_strings_rows_t const *rows,
                                                        sz_size_t *longest, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_to_rows_best */
STRINGZILLA_API sz_status_t sz_strings_to_rows_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                     sz_stream_t stream);
#endif

/**
 *  @copydoc sz_strings_to_tape_workspace_best
 *  @param[in] kind The escaping the call applies.
 */
STRINGZILLA_API sz_status_t sz_strings_escape_workspace_best(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_escape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_escape_workspace_serial(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream);

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_escape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_escape_workspace_cuda(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_escape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_escape_workspace_rocm(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_escape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_escape_workspace_metal(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream);
#endif

/**
 *  @brief Escapes <tt>strings[order[i]]</tt>, or the first @p count strings, for @p kind into a tape.
 *
 *  Writes the caller's @p tape like @c sz_strings_to_tape_best. A byte grows into at most 6 for
 *  JSON and HTML, 4 for terminals, 3 for URLs and 2 for hexadecimal digits, and CSV adds 2 quotes
 *  per string to doubling them.
 *
 *  @param[in] strings The strings to escape, in any layout.
 *  @param[in] order Indices into @p strings, possibly repeated, or null for the first @p count.
 *  @param[in] count Number of strings to write.
 *  @param[in] kind The format to escape for.
 *  @param[in,out] tape The caller's blocks: @c count the strings its offsets hold, one less than
 *      its entries, and @c payload_bytes the bytes its payload holds; neither is replaced, and the
 *      span itself is never written.
 *  @param[in] workspace Scratch of the size the verb's query reports, on @c sz_default_alignment_k,
 *      device-reachable on a device and untouched until the call is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k Fewer offsets in @p tape than @p count strings take, a null
 *    offsets block, a null payload of nonzero bytes, a short @p workspace, or an output sharing a
 *    block with @p strings, all before anything is written.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, an accessor, or strings, an order, blocks or words
 *    the device cannot address.
 */
STRINGZILLA_API sz_status_t sz_strings_escape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                   sz_stream_t stream);

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_serial(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_haswell(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_escape_kind_t kind,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_escape_kind_t kind,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_neon(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_sve(sz_strings_view_t const *strings, sz_size_t const *order,
                                                  sz_size_t count, sz_escape_kind_t kind, sz_strings_span_t const *tape,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                  sz_size_t count, sz_escape_kind_t kind, sz_strings_span_t const *tape,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                          sz_size_t count, sz_escape_kind_t kind,
                                                          sz_strings_span_t const *tape, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                          sz_size_t count, sz_escape_kind_t kind,
                                                          sz_strings_span_t const *tape, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_escape_kind_t kind,
                                                       sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_escape_best */
STRINGZILLA_API sz_status_t sz_strings_escape_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_escape_kind_t kind,
                                                    sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
#endif

/** @copydoc sz_strings_to_tape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_unescape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_serial(sz_size_t count, sz_size_t bytes,
                                                                 sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                 sz_stream_t stream);

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_unescape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_cuda(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_unescape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_rocm(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_unescape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream);
#endif

/**
 *  @brief Unescapes <tt>strings[order[i]]</tt>, or the first @p count strings, from @p kind into a tape.
 *
 *  Writes the caller's @p tape like @c sz_strings_to_tape_best, and no string grows. The first
 *  malformed string and every later one are left empty, writing no payload byte, and the strings
 *  before it are written as when they do not fit, their offsets counting only them.
 *
 *  @param[in] strings The strings to unescape, in any layout.
 *  @param[in] order Indices into @p strings, possibly repeated, or null for the first @p count.
 *  @param[in] count Number of strings to write.
 *  @param[in] kind The format to unescape from.
 *  @param[in,out] tape The caller's blocks: @c count the strings its offsets hold, one less than
 *      its entries, and @c payload_bytes the bytes its payload holds; neither is replaced, and the
 *      span itself is never written.
 *  @param[out] malformed_index The first string holding a malformed sequence, or @p count for none,
 *      in stream order and device-reachable on a device.
 *  @param[in] workspace Scratch of the size the verb's query reports, on @c sz_default_alignment_k,
 *      device-reachable on a device and untouched until the call is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c sz_invalid_utf8_k On the CPU, a malformed sequence; a device reports it in
 *    @p malformed_index alone.
 *  - @c sz_unexpected_dimensions_k Fewer offsets in @p tape than @p count strings take, a null
 *    offsets block or @p malformed_index, a null payload of nonzero bytes, a short @p workspace, or
 *    an output sharing a block with @p strings, all before anything is written.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, an accessor, or strings, an order, blocks or words
 *    the device cannot address.
 */
STRINGZILLA_API sz_status_t sz_strings_unescape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes,
                                                     sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_serial(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_escape_kind_t kind,
                                                       sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                       void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_haswell(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_escape_kind_t kind,
                                                        sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_escape_kind_t kind,
                                                        sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_neon(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_sve(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_escape_kind_t kind,
                                                    sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_escape_kind_t kind,
                                                    sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                            sz_size_t count, sz_escape_kind_t kind,
                                                            sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                            void *workspace, sz_size_t workspace_bytes,
                                                            sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                            sz_size_t count, sz_escape_kind_t kind,
                                                            sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                            void *workspace, sz_size_t workspace_bytes,
                                                            sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                         sz_size_t count, sz_escape_kind_t kind,
                                                         sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_unescape_best */
STRINGZILLA_API sz_status_t sz_strings_unescape_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_escape_kind_t kind,
                                                      sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                      void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

/** @copydoc sz_strings_to_tape_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_best(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_lookup_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_serial(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream);

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_lookup_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_cuda(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_lookup_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_rocm(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_lookup_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream);
#endif

/**
 *  @brief Maps every byte of <tt>strings[order[i]]</tt>, or the first @p count strings, through a
 *      256-entry Look-Up Table @b (LUT) into a tape, the same as <tt>for (char &c : text) c = lut[c]</tt>.
 *
 *  Writes the caller's @p tape like @c sz_strings_to_tape_best, and the mapping keeps every length.
 *  The only verb with an in-place form: when @p strings is the very tape @p tape spans and @p order
 *  is null, the bytes of its first @p count strings are mapped where they lie, offsets untouched.
 *  In place, a last offset past the payload maps no byte: the CPU refuses it, and a GPU, which
 *  cannot refuse once enqueued, leaves the tape as it was.
 *
 *  Can be used to implement some form of string normalization, partially masking punctuation marks,
 *  or converting between different character sets, like uppercase or lowercase. Surprisingly, also
 *  has broad implications in image processing, where channel transformations often use LUTs.
 *
 *  Lowercasing a buffer in place, as a tape of one string:
 *
 *  @code{.c}
 *     #include <ctype.h> // for tolower
 *     #include <stringzilla/strings.h>
 *     int main() {
 *          sz_capability_t capabilities;
 *          char to_lower_lut[256];
 *          for (int i = 0; i < 256; ++i) to_lower_lut[i] = tolower(i);
 *          char buffer[3] = {'A', 'B', 'C'};
 *          sz_u32_t offsets[2] = {0, 3};
 *          sz_strings_span_t tape;
 *          tape.layout = sz_strings_u32_tape_k, tape.count = 1, tape.payload_bytes = 3;
 *          tape.data.u32_tape.data = buffer, tape.data.u32_tape.offsets = offsets;
 *          sz_strings_view_t strings;
 *          sz_strings_from_span(&tape, &strings);
 *          sz_capabilities_enabled_cpu(&capabilities);
 *          sz_strings_lookup_best(&strings, NULL, 1, to_lower_lut, &tape, NULL, 0, capabilities, NULL);
 *          return buffer[0] == 'a' && buffer[1] == 'b' && buffer[2] == 'c' ? 0 : 1;
 *     }
 *  @endcode
 *
 *  @param[in] strings The strings to map, in any layout.
 *  @param[in] order Indices into @p strings, possibly repeated, or null for the first @p count.
 *  @param[in] count Number of strings to write.
 *  @param[in] lut The table to map through, exactly @b 256 bytes long.
 *  @param[in,out] tape The caller's blocks: @c count the strings its offsets hold, one less than
 *      its entries, and @c payload_bytes the bytes its payload holds; neither is replaced, and the
 *      span itself is never written.
 *  @param[in] workspace Scratch of the size the verb's query reports, on @c sz_default_alignment_k,
 *      device-reachable on a device and untouched until the call is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @see Lookup table: https://en.wikipedia.org/wiki/Lookup_table
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k Too few offsets in @p tape, a null offsets block, a null payload
 *    of nonzero bytes, a short @p workspace, or an output sharing a block with @p strings or, on
 *    the CPU, mapped in place past its payload, before any write.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, an accessor, or strings, an order, blocks or words
 *    the device cannot address.
 */
STRINGZILLA_API sz_status_t sz_strings_lookup_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                   sz_stream_t stream);

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_serial(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, char const lut[sz_at_least_(256)],
                                                     sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_haswell(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, char const lut[sz_at_least_(256)],
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, char const lut[sz_at_least_(256)],
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_neon(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_sve(sz_strings_view_t const *strings, sz_size_t const *order,
                                                  sz_size_t count, char const lut[sz_at_least_(256)],
                                                  sz_strings_span_t const *tape, void *workspace,
                                                  sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                  sz_size_t count, char const lut[sz_at_least_(256)],
                                                  sz_strings_span_t const *tape, void *workspace,
                                                  sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                          sz_size_t count, char const lut[sz_at_least_(256)],
                                                          sz_strings_span_t const *tape, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                          sz_size_t count, char const lut[sz_at_least_(256)],
                                                          sz_strings_span_t const *tape, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, char const lut[sz_at_least_(256)],
                                                       sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_lookup_best */
STRINGZILLA_API sz_status_t sz_strings_lookup_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, char const lut[sz_at_least_(256)],
                                                    sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
#endif

/**
 *  @copydoc sz_strings_to_tape_workspace_best
 *  @param[in] form The form the call brings strings into.
 */
STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_best(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_normalize_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_serial(sz_size_t count, sz_size_t bytes,
                                                                  sz_normal_form_t form, sz_size_t *payload_capacity,
                                                                  sz_workspace_t *workspace, sz_stream_t stream);

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_normalize_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_cuda(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_normalize_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_rocm(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_normalize_workspace_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                                 sz_normal_form_t form, sz_size_t *payload_capacity,
                                                                 sz_workspace_t *workspace, sz_stream_t stream);
#endif

/**
 *  @brief Brings <tt>strings[order[i]]</tt>, or the first @p count strings, into the Unicode @p form,
 *      writing them into a tape.
 *
 *  @c sz_normal_form_nfkc_casefold_k gives the keys search engines match on: NFKC with full case
 *  folding and without default-ignorable codepoints, the Unicode toNFKC_Casefold.
 *
 *  Writes the caller's @p tape like @c sz_strings_to_tape_best, a string growing as much as
 *  @c sz_utf8_normalize_target_capacity allows, and passes malformed UTF-8 through. On the CPU a
 *  payload below that bound normalizes a string whose worst case does not fit the room left into
 *  scratch first: the stack's for short strings, or @p workspace, which must then hold the worst
 *  case of the longest string.
 *
 *  @param[in] strings The strings to normalize, in any layout.
 *  @param[in] order Indices into @p strings, possibly repeated, or null for the first @p count.
 *  @param[in] count Number of strings to write.
 *  @param[in] form The normalization form to bring every string into.
 *  @param[in,out] tape The caller's blocks: @c count the strings its offsets hold, one less than
 *      its entries, and @c payload_bytes the bytes its payload holds; neither is replaced, and the
 *      span itself is never written.
 *  @param[in] workspace Scratch of the size the verb's query reports, on @c sz_default_alignment_k,
 *      device-reachable on a device and untouched until the call is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @see UAX #15 Unicode Normalization Forms: https://www.unicode.org/reports/tr15/
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k Fewer offsets in @p tape than @p count strings take, a null
 *    offsets block, a null payload of nonzero bytes, a short @p workspace, or an output sharing a
 *    block with @p strings, all before anything is written.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, an accessor, or strings, an order, blocks or words
 *    the device cannot address.
 */
STRINGZILLA_API sz_status_t sz_strings_normalize_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                      sz_stream_t stream);

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_serial(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_normal_form_t form,
                                                        sz_strings_span_t const *tape, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_haswell(sz_strings_view_t const *strings, sz_size_t const *order,
                                                         sz_size_t count, sz_normal_form_t form,
                                                         sz_strings_span_t const *tape, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                         sz_size_t count, sz_normal_form_t form,
                                                         sz_strings_span_t const *tape, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_neon(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_sve(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_normal_form_t form,
                                                     sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_normal_form_t form,
                                                     sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_v128(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_v128relaxed(sz_strings_view_t const *strings, sz_size_t const *order,
                                                             sz_size_t count, sz_normal_form_t form,
                                                             sz_strings_span_t const *tape, void *workspace,
                                                             sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_loongsonasx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                             sz_size_t count, sz_normal_form_t form,
                                                             sz_strings_span_t const *tape, void *workspace,
                                                             sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_powervsx(sz_strings_view_t const *strings, sz_size_t const *order,
                                                          sz_size_t count, sz_normal_form_t form,
                                                          sz_strings_span_t const *tape, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL

/** @copydoc sz_strings_normalize_best */
STRINGZILLA_API sz_status_t sz_strings_normalize_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_normal_form_t form,
                                                       sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
#endif

/**
 *  @brief Splits @p text at the bytes of @p delimiters into the caller's @p tape of its parts.
 *
 *  With @c sz_split_each_k a text of @c n delimiters always makes @c n + 1 parts, like Python's
 *  <tt>bytes.split(sep)</tt> for a one-byte @c sep, generalized to a set. With @c sz_split_runs_k leading
 *  and trailing runs make no parts, like <tt>bytes.split()</tt> when the set is ASCII whitespace.
 *  Writes in one pass and never allocates: @p length + 1 parts, half that for runs, over @p length
 *  bytes always fit. As a tape verb writes them, every offset the tape holds is the bytes the parts
 *  before it need, and only the parts ending within the payload get their bytes, so a tape holding
 *  every part names in its last offset the bytes all of them need, and a tape of no parts measures
 *  how many there are. The parts are copies, never views of @p text. The word @p count lies apart
 *  from @p tape, its blocks and @p delimiters.
 *
 *  @param[in] text The bytes to split, null only when @p length is zero.
 *  @param[in] length Number of bytes in @p text.
 *  @param[in] delimiters The bytes that separate the parts.
 *  @param[in] kind Whether every delimiter ends a part, or every run of them.
 *  @param[in,out] tape The caller's blocks, as @c sz_strings_to_tape_best takes them, its first
 *      <tt>min(*count, tape->count) + 1</tt> offsets written and its payload unspecified past them.
 *  @param[out] count The parts the whole text splits into, whether or not the tape holds them.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null, as only CPUs split.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k A null offsets block or @p count, a null payload of nonzero
 *    bytes, or @p text overlapping a block of @p tape, all before anything is written.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 */
STRINGZILLA_API sz_status_t sz_strings_split_best(sz_cptr_t text, sz_size_t length, sz_byteset_t const *delimiters,
                                                  sz_split_kind_t kind, sz_strings_span_t const *tape, sz_size_t *count,
                                                  sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_split_best */
STRINGZILLA_API sz_status_t sz_strings_split_serial(sz_cptr_t text, sz_size_t length, sz_byteset_t const *delimiters,
                                                    sz_split_kind_t kind, sz_strings_span_t const *tape,
                                                    sz_size_t *count, sz_stream_t stream);

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_split_best */
STRINGZILLA_API sz_status_t sz_strings_split_icelake(sz_cptr_t text, sz_size_t length, sz_byteset_t const *delimiters,
                                                     sz_split_kind_t kind, sz_strings_span_t const *tape,
                                                     sz_size_t *count, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_split_best */
STRINGZILLA_API sz_status_t sz_strings_split_neon(sz_cptr_t text, sz_size_t length, sz_byteset_t const *delimiters,
                                                  sz_split_kind_t kind, sz_strings_span_t const *tape, sz_size_t *count,
                                                  sz_stream_t stream);
#endif

/**
 *  @brief Splits @p text into the caller's @p tape of lines without their breaks, CR LF as one.
 *
 *  The breaks are those of Python's @c str.splitlines() over UTF-8: LF, CR LF, CR, VT, FF, FS, GS,
 *  RS, NEL, LS and PS, and a final break leaves no empty line after it. Writes like
 *  @c sz_strings_split_best: @p length lines over @p length bytes always fit, every offset the tape
 *  holds is the bytes the lines before it need, and a tape of no parts measures how many there are.
 *  The word @p count lies apart from @p tape and from both of its blocks.
 *
 *  @param[in] text The UTF-8 bytes to split, null only when @p length is zero.
 *  @param[in] length Number of bytes in @p text.
 *  @param[in,out] tape The caller's blocks, as @c sz_strings_split_best takes them.
 *  @param[out] count The lines the whole text splits into, whether or not the tape holds them.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null, as only CPUs split.
 *
 *  @see Python's <tt>str.splitlines</tt>: https://docs.python.org/3/library/stdtypes.html
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k As for @c sz_strings_split_best.
 *  - @c sz_overflow_risk_k A payload of @c UINT32_MAX bytes or more in a tape of 32-bit offsets.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 */
STRINGZILLA_API sz_status_t sz_strings_split_lines_best(sz_cptr_t text, sz_size_t length, sz_strings_span_t const *tape,
                                                        sz_size_t *count, sz_capability_t capabilities,
                                                        sz_stream_t stream);

/** @copydoc sz_strings_split_lines_best */
STRINGZILLA_API sz_status_t sz_strings_split_lines_serial(sz_cptr_t text, sz_size_t length,
                                                          sz_strings_span_t const *tape, sz_size_t *count,
                                                          sz_stream_t stream);

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_split_lines_best */
STRINGZILLA_API sz_status_t sz_strings_split_lines_icelake(sz_cptr_t text, sz_size_t length,
                                                           sz_strings_span_t const *tape, sz_size_t *count,
                                                           sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_split_lines_best */
STRINGZILLA_API sz_status_t sz_strings_split_lines_neon(sz_cptr_t text, sz_size_t length, sz_strings_span_t const *tape,
                                                        sz_size_t *count, sz_stream_t stream);
#endif

/**
 *  @brief Writes row r of @p columns as
 *      <tt>frames[0] + columns[0][r] + frames[1] + … + columns[n-1][r] + frames[n]</tt>, with @p between
 *      written between rows, into @p output; a null @p output only measures into @p length.
 *
 *  Serializes columns as CSV lines, JSON arrays or SQL value lists without a string per cell, and
 *  joins one column with an empty frame on each side like Python's <tt>str.join</tt>.
 *
 *  @param[in] columns The @p columns_count columns of @p rows strings each, in any layouts.
 *  @param[in] columns_count Number of columns, one less than the number of @p frames.
 *  @param[in] rows Number of strings in every column.
 *  @param[in] frames The strings written before, between and after the cells of every row.
 *  @param[in] between The string written between consecutive rows.
 *  @param[out] output Room for exactly @p length bytes, or null to measure them.
 *  @param[in,out] length The bytes the join takes: written when @p output is null, read otherwise.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null, as only CPUs join.
 *
 *  @par Statuses:
 *  - @c sz_bad_alloc_k Measuring overflows the length.
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 */
STRINGZILLA_API sz_status_t sz_strings_join_best(sz_strings_view_t const *columns, sz_size_t columns_count,
                                                 sz_size_t rows, sz_string_view_t const *frames,
                                                 sz_string_view_t between, sz_ptr_t output, sz_size_t *length,
                                                 sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_strings_join_best */
STRINGZILLA_API sz_status_t sz_strings_join_serial(sz_strings_view_t const *columns, sz_size_t columns_count,
                                                   sz_size_t rows, sz_string_view_t const *frames,
                                                   sz_string_view_t between, sz_ptr_t output, sz_size_t *length,
                                                   sz_stream_t stream);

#if STRINGZILLA_TARGET_ICELAKE

/** @copydoc sz_strings_join_best */
STRINGZILLA_API sz_status_t sz_strings_join_icelake(sz_strings_view_t const *columns, sz_size_t columns_count,
                                                    sz_size_t rows, sz_string_view_t const *frames,
                                                    sz_string_view_t between, sz_ptr_t output, sz_size_t *length,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON

/** @copydoc sz_strings_join_best */
STRINGZILLA_API sz_status_t sz_strings_join_neon(sz_strings_view_t const *columns, sz_size_t columns_count,
                                                 sz_size_t rows, sz_string_view_t const *frames,
                                                 sz_string_view_t between, sz_ptr_t output, sz_size_t *length,
                                                 sz_stream_t stream);
#endif

/**
 *  @brief Finds the strings kernel of @p kind, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k
 *  - @c sz_missing_library_k Header-only.
 */
STRINGZILLA_API sz_status_t sz_strings_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                   sz_kernel_punned_t *kernel, sz_capability_t *capability);

#pragma endregion Core API

#pragma region Helper API

/**
 *  @brief Initializes a lookup table for converting ASCII characters to lowercase.
 *  @param[out] lut Lookup table to be initialized. Must be exactly 256 bytes long.
 *  @see SWAR swap case: http://0x80.pl/notesen/2016-01-06-swar-swap-case.html
 *
 *  ASCII characters [A, Z] map to decimals [65, 90], and [a, z] map to [97, 122]. So there are 26
 *  English letters, shifted by 32 values, meaning that a conversion can be done by flipping the 5th
 *  bit of each inappropriate character byte. This, however, breaks for extended ASCII, so a
 *  different solution is needed.
 */
STRINGZILLA_INLINE void sz_strings_lookup_init_lower(char lut[sz_at_least_(256)]) {
    static sz_u8_t const lowered[256] = {
        0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  //
        16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  //
        32,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  //
        48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  //
        64,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, //
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 91,  92,  93,  94,  95,  //
        96,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, //
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, //
        128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, //
        144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, //
        160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, //
        176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, //
        224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, //
        240, 241, 242, 243, 244, 245, 246, 215, 248, 249, 250, 251, 252, 253, 254, 223, //
        224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, //
        240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, //
    };
    for (sz_size_t byte_index = 0; byte_index < 256; ++byte_index) lut[byte_index] = lowered[byte_index];
}

/**
 *  @brief Initializes a lookup table for converting ASCII characters to uppercase.
 *  @param[out] lut Lookup table to be initialized. Must be exactly 256 bytes long.
 *  @see SWAR swap case: http://0x80.pl/notesen/2016-01-06-swar-swap-case.html
 *
 *  ASCII characters [A, Z] map to decimals [65, 90], and [a, z] map to [97, 122]. So there are 26
 *  English letters, shifted by 32 values, meaning that a conversion can be done by flipping the 5th
 *  bit of each inappropriate character byte. This, however, breaks for extended ASCII, so a
 *  different solution is needed.
 */
STRINGZILLA_INLINE void sz_strings_lookup_init_upper(char lut[sz_at_least_(256)]) {
    static sz_u8_t const upped[256] = {
        0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  //
        16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  //
        32,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  //
        48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  //
        64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  //
        80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  //
        96,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  //
        80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  123, 124, 125, 126, 127, //
        128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, //
        144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, //
        160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, //
        176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, //
        192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, //
        208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, //
        192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, //
        208, 209, 210, 211, 212, 213, 214, 247, 216, 217, 218, 219, 220, 221, 222, 255, //
    };
    for (sz_size_t byte_index = 0; byte_index < 256; ++byte_index) lut[byte_index] = upped[byte_index];
}

/**
 *  @brief Initializes a lookup table for converting bytes to ASCII characters.
 *  @param[out] lut Lookup table to be initialized. Must be exactly 256 bytes long.
 */
STRINGZILLA_CONSTEXPR void sz_strings_lookup_init_ascii(char lut[sz_at_least_(256)]) {
    for (sz_size_t byte_index = 0; byte_index < 256; ++byte_index) lut[byte_index] = (sz_u8_t)(byte_index & 0x7F);
}

#pragma endregion Helper API

#if STRINGZILLA_HEADER_ONLY
#include "stringzilla/strings/serial.h"      // `sz_strings_to_tape_serial`
#include "stringzilla/strings/haswell.h"     // `sz_strings_to_tape_haswell`
#include "stringzilla/strings/icelake.h"     // `sz_strings_to_tape_icelake`
#include "stringzilla/strings/neon.h"        // `sz_strings_to_tape_neon`
#include "stringzilla/strings/sve.h"         // `sz_strings_to_tape_sve`
#include "stringzilla/strings/v128relaxed.h" // `sz_strings_to_tape_v128relaxed`
#include "stringzilla/strings/v128.h"        // `sz_strings_to_tape_v128`
#include "stringzilla/strings/rvv.h"         // `sz_strings_to_tape_rvv`
#include "stringzilla/strings/loongsonasx.h" // `sz_strings_to_tape_loongsonasx`
#include "stringzilla/strings/powervsx.h"    // `sz_strings_to_tape_powervsx`
#include "stringzilla/strings/cuda.cuh"      // `sz_strings_to_tape_cuda`
#include "stringzilla/strings/rocm.cuh"      // `sz_strings_to_tape_rocm`
#include "stringzilla/strings/metal.h"       // `sz_strings_to_tape_metal`
#endif                                       // STRINGZILLA_HEADER_ONLY

/*  Header-only builds link no library, so their dispatch points only report it missing. */
#if STRINGZILLA_HEADER_ONLY

STRINGZILLA_API sz_status_t sz_strings_to_tape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                    sz_stream_t stream) {
    sz_unused_(strings), sz_unused_(order), sz_unused_(count), sz_unused_(workspace), sz_unused_(workspace_bytes),
        sz_unused_(tape), sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_to_rows_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(strings), sz_unused_(order), sz_unused_(count), sz_unused_(rows), sz_unused_(longest),
        sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_escape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                   sz_stream_t stream) {
    sz_unused_(strings), sz_unused_(order), sz_unused_(count), sz_unused_(kind), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(tape), sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_unescape_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes,
                                                     sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(strings), sz_unused_(order), sz_unused_(count), sz_unused_(kind), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(tape), sz_unused_(malformed_index), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_lookup_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                   sz_stream_t stream) {
    sz_unused_(strings), sz_unused_(order), sz_unused_(count), sz_unused_(lut), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(tape), sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_normalize_best(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_capability_t capabilities,
                                                      sz_stream_t stream) {
    sz_unused_(strings), sz_unused_(order), sz_unused_(count), sz_unused_(form), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(tape), sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_split_best(sz_cptr_t text, sz_size_t length, sz_byteset_t const *delimiters,
                                                  sz_split_kind_t kind, sz_strings_span_t const *tape, sz_size_t *count,
                                                  sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(text), sz_unused_(length), sz_unused_(delimiters), sz_unused_(kind), sz_unused_(tape), sz_unused_(count),
        sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_split_lines_best(sz_cptr_t text, sz_size_t length, sz_strings_span_t const *tape,
                                                        sz_size_t *count, sz_capability_t capabilities,
                                                        sz_stream_t stream) {
    sz_unused_(text), sz_unused_(length), sz_unused_(tape), sz_unused_(count), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_join_best(sz_strings_view_t const *columns, sz_size_t columns_count,
                                                 sz_size_t rows, sz_string_view_t const *frames,
                                                 sz_string_view_t between, sz_ptr_t output, sz_size_t *length,
                                                 sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(columns), sz_unused_(columns_count), sz_unused_(rows), sz_unused_(frames), sz_unused_(between),
        sz_unused_(output), sz_unused_(length), sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(count), sz_unused_(bytes), sz_unused_(payload_capacity), sz_unused_(workspace), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_best(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(count), sz_unused_(bytes), sz_unused_(payload_capacity), sz_unused_(workspace), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_escape_workspace_best(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(count), sz_unused_(bytes), sz_unused_(kind), sz_unused_(payload_capacity), sz_unused_(workspace),
        sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_best(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(count), sz_unused_(bytes), sz_unused_(payload_capacity), sz_unused_(workspace), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_best(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(count), sz_unused_(bytes), sz_unused_(form), sz_unused_(payload_capacity), sz_unused_(workspace),
        sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_strings_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                   sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_unused_(kind), sz_unused_(capabilities);
    *kernel = STRINGZILLA_NULL, *capability = 0;
    return sz_missing_library_k;
}

#endif // STRINGZILLA_HEADER_ONLY

#ifdef __cplusplus
}
#endif // __cplusplus
#endif // STRINGZILLA_STRINGS_H_
