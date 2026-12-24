/**
 *  @file test/header_rocm_streams.hip
 *  @author Ash Vardanian
 *  @date December 20, 2026
 *  @brief Creates a stream in a header-only unit without ROCm kernels.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#undef STRINGZILLA_TARGET_ROCM
#define STRINGZILLA_TARGET_ROCM 0
#include "stringzilla/capabilities.h" // `sz_stream_init_rocm`

namespace ashvardanian::stringzilla::test {

sz_status_t stream_init_without_kernels(sz_size_t ordinal, sz_stream_t *stream) {
    return sz_stream_init_rocm(ordinal, stream);
}

} // namespace ashvardanian::stringzilla::test
