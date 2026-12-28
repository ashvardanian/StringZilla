/**
 *  @file bench/cross_loongarch64.cpp
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Kernel benchmarks - LoongArch family: LASX.
 */
#include "cross.hpp" // `bench_utf8_wordbreaks_kernels`

namespace ashvardanian::stringzilla::bench {

void bench_cross_loongarch64([[maybe_unused]] environment_t &env) {
#if STRINGZILLA_TARGET_LOONGSONASX
    if (section(env, "Cross LoongArch LASX", sz_cap_loongsonasx_k)) {
        bench_find_kernels<sz_find_loongsonasx, sz_rfind_loongsonasx>(env, "loongsonasx");
        bench_find_byte_kernels<sz_find_byte_loongsonasx, sz_rfind_byte_loongsonasx>(env, "loongsonasx");
        bench_find_byteset_kernels<sz_find_byteset_loongsonasx, sz_rfind_byteset_loongsonasx>(env, "loongsonasx");
        bench_utf8_count_kernels<sz_utf8_count_loongsonasx>(env, "loongsonasx");
        bench_utf8_seek_kernels<sz_utf8_seek_loongsonasx>(env, "loongsonasx");
        bench_utf8_decode_kernels<sz_utf8_decode_loongsonasx>(env, "loongsonasx");
        bench_utf8_newlines_kernels<sz_utf8_newlines_loongsonasx>(env, "loongsonasx");
        bench_utf8_whitespaces_kernels<sz_utf8_whitespaces_loongsonasx>(env, "loongsonasx");
        bench_utf8_delimiters_kernels<sz_utf8_delimiters_loongsonasx>(env, "loongsonasx");
        bench_utf8_wordbreaks_kernels<sz_utf8_wordbreaks_loongsonasx>(env, "loongsonasx");
        bench_utf8_normalize_kernels<sz_utf8_normalize_loongsonasx>(env, "loongsonasx");
        bench_utf8_find_denormalized_kernels<sz_utf8_find_denormalized_loongsonasx>(env, "loongsonasx");
        bench_utf8_uncased_fold_kernels<sz_utf8_uncased_fold_loongsonasx>(env, "loongsonasx");
        bench_utf8_uncased_search_kernels<sz_utf8_uncased_search_loongsonasx>(env, "loongsonasx");
        bench_utf8_uncased_order_kernels<sz_utf8_uncased_order_loongsonasx>(env, "loongsonasx");
        bench_bytesum_kernels<sz_bytesum_loongsonasx>(env, "loongsonasx");
        bench_hash_kernels<sz_hash_loongsonasx>(env, "loongsonasx");
        bench_hash_strings_kernels<sz_hash_strings_loongsonasx>(env, "loongsonasx");
        bench_hash_stream_kernels<sz_hash_state_init_loongsonasx, sz_hash_state_update_loongsonasx,
                                  sz_hash_state_digest_loongsonasx>(env, "loongsonasx");
        bench_sha256_kernels<sz_sha256_state_init_loongsonasx, sz_sha256_state_update_loongsonasx,
                             sz_sha256_state_digest_loongsonasx>(env, "loongsonasx");
        bench_equal_kernels<sz_equal_loongsonasx>(env, "loongsonasx");
        bench_order_kernels<sz_order_loongsonasx>(env, "loongsonasx");
        bench_fill_random_kernels<sz_fill_random_loongsonasx>(env, "loongsonasx");
        bench_strings_kernels<sz_strings_to_tape_loongsonasx, sz_strings_escape_loongsonasx,
                              sz_strings_unescape_loongsonasx, sz_strings_lookup_loongsonasx,
                              sz_strings_normalize_loongsonasx>(env, "loongsonasx");
    }
#endif // STRINGZILLA_TARGET_LOONGSONASX
}

} // namespace ashvardanian::stringzilla::bench
