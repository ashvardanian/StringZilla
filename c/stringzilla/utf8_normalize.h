/**
 *  @file c/stringzilla/utf8_normalize.h
 *  @author Ash Vardanian
 *  @date June 14, 2026
 *  @brief Hardware-accelerated single-pass Unicode normalization, from NFD to NFKC_Casefold.
 *
 *  Includes core APIs:
 *
 *  - @c sz_utf8_normalize_best - transform UTF-8 text into a Unicode normalization form
 *  - @c sz_utf8_find_denormalized_best - find the first byte breaking a normalization form, if any
 *
 *  Normalization is built from three UAX #15 primitives - decomposition, canonical ordering, and
 *  composition - sharing one ISA-agnostic table set (<tt>utf8_normalize/tables.h</tt>, generated from the
 *  UCD by the recipe embedded in that header). It is intentionally locale-independent.
 *  NFKC_Casefold is the UAX #44 toNFKC_Casefold: every codepoint maps to its NFKC_CF image, empty
 *  for the default ignorables, and the result recomposes to NFC.
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_H_
#define STRINGZILLA_UTF8_NORMALIZE_H_

#include "stringzilla/types.h"        // `sz_normal_form_t`, `sz_size_t`, `sz_cptr_t`
#include "stringzilla/capabilities.h" // `sz_kernel_kind_t`, `sz_kernel_punned_t`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Core API

/**
 *  @brief Transform a UTF-8 string into a Unicode normalization form.
 *
 *  @section utf8_normalize_buffer_sizing Buffer Sizing
 *
 *  The target must hold @ref sz_utf8_normalize_target_capacity bytes for @p source_length
 *  and @p form: NFD and NFC grow a byte into 3 at most, NFKD, NFKC and NFKC_Casefold into
 *  11, for U+FDFA.
 *
 *  Malformed UTF-8 is handled losslessly: any byte that does not begin a well-formed codepoint is
 *  an opaque 1-byte barrier - it is passed through unchanged, does not decompose, compose, or take
 *  part in canonical ordering, and processing resyncs at the next byte. NFKC_Casefold keeps the
 *  default ignorable right after such a byte, which erased would let it fuse with the bytes beyond.
 *
 *  On CUDA, ROCm and Metal normalization is enqueued on @p stream, which names the device: the
 *  source, target and length slot must be memory that device reaches, and the length lands once
 *  @p stream is joined. Calls allocate no output and join nothing, and only Metal allocates
 *  scratch, for a source past 16 KB. On CUDA and ROCm creating or adopting a stream uploads the
 *  normalization tables once, into a device block the stream owns and frees with it; Metal embeds
 *  them in its compiled library and requires buffers from @c sz_allocator_init_unified_metal.
 *
 *  @param[in] source UTF-8 string to normalize.
 *  @param[in] source_length Number of bytes in @p source.
 *  @param[in] form A @c sz_normal_form_t: NFD, NFC, NFKD, NFKC or NFKC_Casefold.
 *  @param[out] target Buffer to receive the normalized UTF-8 string.
 *  @param[out] target_length Number of bytes written to @p target.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, which also names the
 *      device, required: a null stream names the CPU.
 *  @warning No bounds checking is performed on @p target.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 *  - @c sz_device_memory_mismatch_k On a GPU, a buffer or a @p stream the device cannot use.
 *  - @c sz_unexpected_dimensions_k On a GPU, a text whose expanded length cannot be counted.
 */
STRINGZILLA_API sz_status_t sz_utf8_normalize_best(                   //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, //
    sz_ptr_t target, sz_size_t *target_length,                        //
    sz_capability_t capabilities, sz_stream_t stream);

/**
 *  @brief Locate the first byte that breaks a normalization form.
 *
 *  Malformed UTF-8 is treated losslessly: any byte that does not begin a well-formed codepoint is
 *  an opaque, inert 1-byte barrier (never a violation), and the scan resyncs at the next byte.
 *
 *  @param[in] source UTF-8 string to test.
 *  @param[in] source_length Number of bytes in @p source.
 *  @param[in] form A @c sz_normal_form_t: NFD, NFC, NFKD, NFKC or NFKC_Casefold.
 *  @param[out] match @c STRINGZILLA_NULL_CHAR if @p source is already in @p form, else a pointer to
 *      the first byte of the first codepoint breaking it: a non-Yes QC or out of canonical order.
 *      It may compose or reorder backwards, so resume normalizing from the starter before it.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k No capability in @p capabilities has it.
 */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_best(                             //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, //
    sz_capability_t capabilities, sz_stream_t stream);

/**
 *  @brief Finds the UTF-8 normalization kernel of @p kind, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k
 *  - @c sz_missing_library_k Header-only.
 */
STRINGZILLA_API sz_status_t sz_utf8_normalize_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                          sz_kernel_punned_t *kernel, sz_capability_t *capability);

#pragma endregion

#pragma region Platform Specific Backends

/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_serial(                                  //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_serial( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_haswell(                                 //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_haswell( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SKYLAKE
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_skylake(                                 //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_skylake( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_icelake(                                 //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_icelake( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_neon(                                    //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_neon( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_sve(                                     //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_sve( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE2
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_sve2(                                    //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_sve2( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_rvv(                                     //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_rvv( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_v128(                                    //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_v128( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128RELAXED
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_v128relaxed(                             //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_v128relaxed( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_loongsonasx(                             //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_loongsonasx( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_powervsx(                                //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);

/** @copydoc sz_utf8_find_denormalized_best */
STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_powervsx( //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_cuda(                                    //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_rocm(                                    //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL
/** @copydoc sz_utf8_normalize_best */
STRINGZILLA_API sz_status_t sz_utf8_normalize_metal(                                   //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, //
    sz_size_t *target_length, sz_stream_t stream);
#endif

#pragma endregion

#pragma region Backends

#if STRINGZILLA_HEADER_ONLY
#include "stringzilla/utf8_normalize/serial.h"  // `sz_size_t`
#include "stringzilla/utf8_normalize/haswell.h" // `sz_utf8_normalize_haswell`
#include "stringzilla/utf8_normalize/skylake.h" // `sz_utf8_normalize_skylake`
#include "stringzilla/utf8_normalize/icelake.h" // `sz_utf8_normalize_icelake`; includes skylake.h, and the guard makes the double-include safe
#include "stringzilla/utf8_normalize/neon.h" // `sz_utf8_normalize_neon`
#include "stringzilla/utf8_normalize/sve.h"  // `sz_utf8_normalize_sve`
#include "stringzilla/utf8_normalize/sve2.h" // `sz_utf8_normalize_sve2`; includes sve.h, and the guard makes the double-include safe
#include "stringzilla/utf8_normalize/rvv.h"  // `sz_utf8_normalize_rvv`
#include "stringzilla/utf8_normalize/v128.h" // `sz_utf8_normalize_v128`
#include "stringzilla/utf8_normalize/v128relaxed.h" // `sz_utf8_normalize_v128relaxed`; includes v128.h, and the guard makes the double-include safe
#include "stringzilla/utf8_normalize/loongsonasx.h" // `sz_utf8_normalize_loongsonasx`
#include "stringzilla/utf8_normalize/powervsx.h"    // `sz_utf8_normalize_powervsx`
#include "stringzilla/utf8_normalize/cuda.cuh"      // `sz_utf8_normalize_cuda`
#include "stringzilla/utf8_normalize/rocm.cuh"      // `sz_utf8_normalize_rocm`
#include "stringzilla/utf8_normalize/metal.h"       // `sz_utf8_normalize_metal`
#endif                                              // STRINGZILLA_HEADER_ONLY

#pragma endregion

#if STRINGZILLA_HEADER_ONLY

STRINGZILLA_API sz_status_t sz_utf8_normalize_best(                   //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, //
    sz_ptr_t target, sz_size_t *target_length,                        //
    sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(source), sz_unused_(source_length), sz_unused_(form), sz_unused_(target), sz_unused_(target_length),
        sz_unused_(capabilities), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_best(                             //
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_cptr_t *match, //
    sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(source), sz_unused_(source_length), sz_unused_(form), sz_unused_(match), sz_unused_(capabilities),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_utf8_normalize_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                          sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_unused_(kind), sz_unused_(capabilities);
    *kernel = STRINGZILLA_NULL, *capability = 0;
    return sz_missing_library_k;
}

#endif // STRINGZILLA_HEADER_ONLY

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_UTF8_NORMALIZE_H_
