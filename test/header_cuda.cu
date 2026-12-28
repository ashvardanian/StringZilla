/**
 *  @file test/header_cuda.cu
 *  @author Ash Vardanian
 *  @date December 20, 2026
 *  @brief Normalizes on a stream created by a header-only unit without CUDA kernels.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstdio>  // `std::printf`
#include <cstring> // `std::memcmp`, `std::memcpy`

#include "stringzilla/utf8_normalize.h" // `sz_utf8_normalize_cuda`, `sz_allocate_pinned_cuda_`

namespace ashvardanian::stringzilla::test {
sz_status_t stream_init_without_kernels(sz_size_t ordinal, sz_stream_t *stream);
} // namespace ashvardanian::stringzilla::test

int main() {
    using ashvardanian::stringzilla::test::stream_init_without_kernels;
    constexpr char text[] = "Caf\xC3\xA9 \xED\x95\x9C\xEA\xB5\xAD";
    constexpr char expected[] = "Cafe\xCC\x81 \xE1\x84\x92\xE1\x85\xA1\xE1\x86\xAB\xE1\x84\x80\xE1\x85\xAE\xE1\x86\xA8";
    constexpr sz_size_t length = sizeof(text) - 1, expected_length = sizeof(expected) - 1;
    constexpr sz_size_t capacity = sz_utf8_normalize_target_capacity(length, sz_normal_form_nfd_k);
    sz_stream_t stream = nullptr;
    sz_status_t status = stream_init_without_kernels(0, &stream);
    if (status == sz_missing_gpu_k) {
        std::printf("No CUDA device, skipped\n");
        return 77;
    }
    if (status != sz_success_k) {
        std::printf("A stream made without the CUDA kernels: status %d, failed\n", (int)status);
        return 1;
    }
    constexpr sz_size_t bytes = sizeof(sz_size_t) + length + capacity;
    sz_size_t *const target_length = static_cast<sz_size_t *>(sz_allocate_pinned_cuda_(bytes, nullptr, stream));
    if (!target_length) {
        sz_stream_free_cuda(stream);
        return 1;
    }
    char *const source = reinterpret_cast<char *>(target_length + 1);
    char *const target = source + length;
    std::memcpy(source, text, length);
    status = sz_utf8_normalize_cuda(source, length, sz_normal_form_nfd_k, target, target_length, stream);
    sz_status_t const joined = sz_stream_synchronize_cuda(stream);
    if (status == sz_success_k) status = joined;
    bool const passed = status == sz_success_k && *target_length == expected_length &&
                        std::memcmp(target, expected, expected_length) == 0;
    std::printf("NFD on a stream made without the CUDA kernels: status %d, %s\n", (int)status,
                passed ? "passed" : "failed");
    sz_free_pinned_cuda_(target_length, bytes, nullptr, stream);
    sz_stream_free_cuda(stream);
    return passed ? 0 : 1;
}
