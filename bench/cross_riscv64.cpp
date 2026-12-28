/**
 *  @file bench/cross_riscv64.cpp
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Kernel benchmarks - RISC-V family: RVV, RVV Crypto.
 */
#include "cross.hpp" // `bench_sha256_kernels`

namespace ashvardanian::stringzilla::bench {

void bench_cross_riscv64([[maybe_unused]] environment_t &env) {
#if STRINGZILLA_TARGET_RVV
    if (section(env, "Cross RVV", sz_cap_rvv_k)) {
        bench_find_kernels<sz_find_rvv, sz_rfind_rvv>(env, "rvv");
        bench_find_byte_kernels<sz_find_byte_rvv, sz_rfind_byte_rvv>(env, "rvv");
        bench_find_byteset_kernels<sz_find_byteset_rvv, sz_rfind_byteset_rvv>(env, "rvv");
        bench_utf8_count_kernels<sz_utf8_count_rvv>(env, "rvv");
        bench_utf8_seek_kernels<sz_utf8_seek_rvv>(env, "rvv");
        bench_utf8_decode_kernels<sz_utf8_decode_rvv>(env, "rvv");
        bench_utf8_newlines_kernels<sz_utf8_newlines_rvv>(env, "rvv");
        bench_utf8_whitespaces_kernels<sz_utf8_whitespaces_rvv>(env, "rvv");
        bench_utf8_delimiters_kernels<sz_utf8_delimiters_rvv>(env, "rvv");
        bench_utf8_wordbreaks_kernels<sz_utf8_wordbreaks_rvv>(env, "rvv");
        bench_utf8_normalize_kernels<sz_utf8_normalize_rvv>(env, "rvv");
        bench_utf8_find_denormalized_kernels<sz_utf8_find_denormalized_rvv>(env, "rvv");
        bench_utf8_uncased_fold_kernels<sz_utf8_uncased_fold_rvv>(env, "rvv");
        bench_utf8_uncased_search_kernels<sz_utf8_uncased_search_rvv>(env, "rvv");
        bench_utf8_uncased_order_kernels<sz_utf8_uncased_order_rvv>(env, "rvv");
        bench_bytesum_kernels<sz_bytesum_rvv>(env, "rvv");
        bench_hash_kernels<sz_hash_rvv>(env, "rvv");
        bench_hash_stream_kernels<sz_hash_state_init_rvv, sz_hash_state_update_rvv, sz_hash_state_digest_rvv>(env,
                                                                                                              "rvv");
        bench_sha256_kernels<sz_sha256_state_init_rvv, sz_sha256_state_update_rvv, sz_sha256_state_digest_rvv>(env,
                                                                                                               "rvv");
        bench_equal_kernels<sz_equal_rvv>(env, "rvv");
        bench_order_kernels<sz_order_rvv>(env, "rvv");
        bench_fill_random_kernels<sz_fill_random_rvv>(env, "rvv");
        bench_strings_kernels<sz_strings_to_tape_rvv, sz_strings_escape_rvv, sz_strings_unescape_rvv,
                              sz_strings_lookup_rvv, sz_strings_normalize_rvv>(env, "rvv");
        bench_sort_order_kernels<sz_sort_order_rvv, sz_sort_uncased_order_rvv>(env, "rvv");
    }
#endif // STRINGZILLA_TARGET_RVV
#if STRINGZILLA_TARGET_RVVCRYPTO
    if (section(env, "Cross RVV Crypto", sz_cap_rvvcrypto_k)) {
        bench_hash_kernels<sz_hash_rvvcrypto>(env, "rvvcrypto");
        bench_hash_strings_kernels<sz_hash_strings_rvvcrypto>(env, "rvvcrypto");
        bench_hash_multiseed_kernels<sz_hash_multiseed_rvvcrypto>(env, "rvvcrypto");
        bench_sha256_kernels<sz_sha256_state_init_rvvcrypto, sz_sha256_state_update_rvvcrypto,
                             sz_sha256_state_digest_rvvcrypto>(env, "rvvcrypto");
        bench_sha256_multistate_kernels<sz_sha256_multistate_update_rvvcrypto, sz_sha256_multistate_digest_rvvcrypto>(
            env, "rvvcrypto");
        bench_aes256_ctr_kernels<sz_aes256_key_init_rvvcrypto, sz_aes256_ctr_xor_rvvcrypto>(env, "rvvcrypto");
        bench_aes256_gcm_kernels<sz_aes256_gcm_key_init_rvvcrypto, sz_aes256_gcm_encrypt_rvvcrypto>(env, "rvvcrypto");
        bench_aes256_gcm_stream_kernels<sz_aes256_gcm_key_init_rvvcrypto, sz_aes256_gcm_encryptor_init_rvvcrypto,
                                        sz_aes256_gcm_encryptor_update_rvvcrypto,
                                        sz_aes256_gcm_encryptor_digest_rvvcrypto>(env, "rvvcrypto");
    }
#endif // STRINGZILLA_TARGET_RVVCRYPTO
}

} // namespace ashvardanian::stringzilla::bench
