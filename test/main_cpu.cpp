/**
 *  @file test/main_cpu.cpp
 *  @author Ash Vardanian
 *  @date December 21, 2023
 *  @brief CPU test entry point: registers the family suites over the dispatch points and the kernel
 *      cross-checks of every architecture.
 *
 *  Three executables share it. @b stringzilla_test links the static library and cross-checks
 *  every kernel the library defines, @b stringzilla_shared_test links the shared library with
 *  every capability off, so only the dispatch points run, and @b stringzilla_cpu_header_test
 *  compiles the kernels inline, where the dispatch points are stubs, running the cross-checks and
 *  the stubs alone. The header-only one reaches the library only through the C ABI and the
 *  containers, as the C++ SDK links the library.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#undef STRINGZILLA_DEBUG
#define STRINGZILLA_DEBUG 1 // ! Enforce aggressive logging in this translation unit

#include <map>         // `std::map`
#include <string>      // `std::string` baseline
#include <string_view> // `std::string_view` baseline
#include <vector>      // `std::vector`

#include <fmt/format.h> // `fmt::println`

#include "stringzilla/stringzilla.h" // `sz_capability_t`, `sz_status_t`
#include "stringzilla/string.hpp"    // `sz::string_view_t`, `sz::string`, the containers header-only runners keep

#include "harness.hpp" // `start_test_run`, `run_test_case`, `finish_test_run`

using namespace ashvardanian::stringzilla::test;

/*  Instantiate all the templates to make the symbols visible and also check for weird compilation
 *  errors on uncommon paths. */
template class std::basic_string_view<char>;
template class sz::string_slice<char>;
template class std::basic_string<char>;
template class sz::string<>;
template class sz::string_slice<char const>;

template class std::vector<sz::string_view_t>;
template class std::map<sz::string_view_t, int>;

namespace ashvardanian::stringzilla::test {

/** The header-only stub of @p best_, called with value-initialized operands, which it never reads,
 *  reports the missing library. */
template <auto best_>
void test_missing_library() {
    sz_status_t const status = []<typename... arguments_types_>(sz_status_t (*best)(arguments_types_...)) {
        return best(arguments_types_ {}...);
    }(best_);
    expect_equal(status, sz_missing_library_k, "a header-only dispatch point ran a kernel");
}

/** Each family's finder picks what @c sz_find_kernel_punned picks for the family's kinds and misses
 *  every other kind, while a header-only build reports the missing library from all of them, and a
 *  mask of GPU capabilities alone finds no CPU kernel. */
void test_find_kernel_unit() {
    sz_status_t (*const find_kernels[])(sz_kernel_kind_t, sz_capability_t, sz_kernel_punned_t *, sz_capability_t *) = {
        sz_compare_find_kernel,
        sz_strings_find_kernel,
        sz_find_find_kernel,
        sz_hash_find_kernel,
        sz_cipher_find_kernel,
        sz_sort_find_kernel,
        sz_intersect_find_kernel,
        sz_utf8_runes_find_kernel,
        sz_utf8_tokens_find_kernel,
        sz_utf8_wordbreaks_find_kernel,
        sz_utf8_graphemes_find_kernel,
        sz_utf8_sentences_find_kernel,
        sz_utf8_linebreaks_find_kernel,
        sz_utf8_normalize_find_kernel,
        sz_utf8_uncased_fold_find_kernel,
        sz_utf8_uncased_find_kernel,
        sz_levenshtein_find_kernel,
        sz_ngrams_find_kernel,
        sz_substrings_find_kernel,
        sz_regex_find_kernel,
        sz_subdocuments_find_kernel,
    };
    sz_status_t const missing = STRINGZILLA_HEADER_ONLY ? sz_missing_library_k : sz_missing_kernel_k;
    sz_kernel_punned_t const poison = reinterpret_cast<sz_kernel_punned_t>(&test_find_kernel_unit);
    sz_capability_t enabled = 0;
    sz_unused_(sz_capabilities_enabled_cpu(&enabled));
    for (int kind = sz_kernel_unknown_k; kind <= sz_kernel_subdocuments_workspace_k; ++kind) {
        sz_kernel_kind_t const kernel_kind = static_cast<sz_kernel_kind_t>(kind);
        sz_kernel_punned_t expected_kernel = poison;
        sz_capability_t expected_capability = sz_cap_serial_k;
        sz_status_t const expected = sz_find_kernel_punned(kernel_kind, enabled, &expected_kernel,
                                                           &expected_capability);
        expect_true(expected == sz_success_k || (expected == missing && !expected_kernel && !expected_capability));
        std::size_t owners = 0;
        for (auto find_kernel : find_kernels) {
            sz_kernel_punned_t kernel = poison;
            sz_capability_t capability = sz_cap_serial_k;
            sz_status_t const status = find_kernel(kernel_kind, enabled, &kernel, &capability);
            if (status == sz_success_k) expect_true(kernel == expected_kernel && capability == expected_capability);
            else expect_true(status == missing && !kernel && !capability);
            owners += status == sz_success_k;
        }
        expect_equal(owners, expected == sz_success_k ? 1u : 0u);
        sz_kernel_punned_t gpu_kernel = poison;
        sz_capability_t gpu_capability = sz_cap_serial_k;
        sz_status_t const gpu = sz_find_kernel_punned(kernel_kind, sz_cap_gpus_k, &gpu_kernel, &gpu_capability);
        if (gpu == sz_success_k) expect_true(gpu_capability && !(gpu_capability & sz_cap_cpus_k));
        else expect_true(gpu == missing && !gpu_kernel && !gpu_capability);
    }
}

/** The GPUs @c STRINGZILLA_DEVICES names, exiting when one is unavailable, or else the first of
 *  each kind present. */
std::vector<device_selection_t> selected_devices() {
    std::optional<std::vector<device_selection_t>> const &requested = test_run.settings.devices;
    std::vector<device_selection_t> devices;
    if constexpr (STRINGZILLA_HEADER_ONLY) {
        if (requested) {
            fmt::println(stderr, "This header-only executable accepts only CPU workloads");
            std::exit(1);
        }
        return devices;
    }
    if (requested) {
        for (device_selection_t const &selection : *requested) {
            sz_status_t const status = check_device(selection);
            if (status != sz_success_k) {
                fmt::println(stderr, "Device {}:{} is unavailable (status {})", device_name(selection.vendor),
                             selection.ordinal, static_cast<int>(status));
                std::exit(1);
            }
            devices.push_back(selection);
        }
    }
    else {
        for (sz_capability_t vendor : {sz_cap_cuda_k, sz_cap_rocm_k, sz_cap_metal_k})
            if (check_device({vendor, 0}) == sz_success_k) devices.push_back({vendor, 0});
    }
    return devices;
}

/** A switch reads a following value, like @c off, and leaves a following flag to itself. */
void test_switch_values_unit() {
    char program[] = "stringzilla_test", flag[] = "--no-skips", off[] = "off";
    char filter[] = "--filter", pattern[] = "^test_switch_values_unit$";
    char *disabled[] = {program, flag, off, nullptr};
    char *filtered[] = {program, flag, filter, pattern, nullptr};
    expect_true(!read_flag_setting(3, disabled, "STRINGZILLA_SWITCH_UNSET", flag));
    expect_true(read_flag_setting(4, filtered, "STRINGZILLA_SWITCH_UNSET", flag));
    char const *const filter_text = setting_text(4, filtered, "STRINGZILLA_FILTER_UNSET", filter, true);
    expect_true(filter_text && std::strcmp(filter_text, pattern) == 0);
}

} // namespace ashvardanian::stringzilla::test

int main(int argc, char **argv) {
    start_test_run(argc, argv);
    std::vector<device_selection_t> const devices = selected_devices();

    run_test_case("switch_values_unit", test_switch_values_unit);
    run_test_case("find_kernel_unit", test_find_kernel_unit);

#if STRINGZILLA_HEADER_ONLY
    run_test_case("missing_library<sz_stream_synchronize_best>", test_missing_library<sz_stream_synchronize_best>);
    run_test_case("missing_library<sz_equal_best>", test_missing_library<sz_equal_best>);
    run_test_case("missing_library<sz_order_best>", test_missing_library<sz_order_best>);
    run_test_case("missing_library<sz_strings_to_tape_best>", test_missing_library<sz_strings_to_tape_best>);
    run_test_case("missing_library<sz_strings_to_tape_workspace_best>",
                  test_missing_library<sz_strings_to_tape_workspace_best>);
    run_test_case("missing_library<sz_strings_to_rows_best>", test_missing_library<sz_strings_to_rows_best>);
    run_test_case("missing_library<sz_strings_escape_best>", test_missing_library<sz_strings_escape_best>);
    run_test_case("missing_library<sz_strings_escape_workspace_best>",
                  test_missing_library<sz_strings_escape_workspace_best>);
    run_test_case("missing_library<sz_strings_unescape_best>", test_missing_library<sz_strings_unescape_best>);
    run_test_case("missing_library<sz_strings_unescape_workspace_best>",
                  test_missing_library<sz_strings_unescape_workspace_best>);
    run_test_case("missing_library<sz_strings_lookup_best>", test_missing_library<sz_strings_lookup_best>);
    run_test_case("missing_library<sz_strings_lookup_workspace_best>",
                  test_missing_library<sz_strings_lookup_workspace_best>);
    run_test_case("missing_library<sz_strings_normalize_best>", test_missing_library<sz_strings_normalize_best>);
    run_test_case("missing_library<sz_strings_normalize_workspace_best>",
                  test_missing_library<sz_strings_normalize_workspace_best>);
    run_test_case("missing_library<sz_strings_split_best>", test_missing_library<sz_strings_split_best>);
    run_test_case("missing_library<sz_strings_split_lines_best>", test_missing_library<sz_strings_split_lines_best>);
    run_test_case("missing_library<sz_strings_join_best>", test_missing_library<sz_strings_join_best>);
    run_test_case("missing_library<sz_allocator_init_unified_best>",
                  test_missing_library<sz_allocator_init_unified_best>);
    run_test_case("missing_library<sz_allocator_init_device_best>",
                  test_missing_library<sz_allocator_init_device_best>);
    run_test_case("missing_library<sz_allocator_init_pinned_best>",
                  test_missing_library<sz_allocator_init_pinned_best>);
    run_test_case("missing_library<sz_memory_copy_best>", test_missing_library<sz_memory_copy_best>);
    run_test_case("missing_library<sz_find_byte_best>", test_missing_library<sz_find_byte_best>);
    run_test_case("missing_library<sz_rfind_byte_best>", test_missing_library<sz_rfind_byte_best>);
    run_test_case("missing_library<sz_find_best>", test_missing_library<sz_find_best>);
    run_test_case("missing_library<sz_rfind_best>", test_missing_library<sz_rfind_best>);
    run_test_case("missing_library<sz_find_byteset_best>", test_missing_library<sz_find_byteset_best>);
    run_test_case("missing_library<sz_rfind_byteset_best>", test_missing_library<sz_rfind_byteset_best>);
    run_test_case("missing_library<sz_find_strings_best>", test_missing_library<sz_find_strings_best>);
    run_test_case("missing_library<sz_bytesum_best>", test_missing_library<sz_bytesum_best>);
    run_test_case("missing_library<sz_hash_best>", test_missing_library<sz_hash_best>);
    run_test_case("missing_library<sz_hash_multiseed_best>", test_missing_library<sz_hash_multiseed_best>);
    run_test_case("missing_library<sz_hash_strings_best>", test_missing_library<sz_hash_strings_best>);
    run_test_case("missing_library<sz_hash_state_init_best>", test_missing_library<sz_hash_state_init_best>);
    run_test_case("missing_library<sz_hash_state_update_best>", test_missing_library<sz_hash_state_update_best>);
    run_test_case("missing_library<sz_hash_state_digest_best>", test_missing_library<sz_hash_state_digest_best>);
    run_test_case("missing_library<sz_fill_random_best>", test_missing_library<sz_fill_random_best>);
    run_test_case("missing_library<sz_sha256_state_init_best>", test_missing_library<sz_sha256_state_init_best>);
    run_test_case("missing_library<sz_sha256_state_update_best>", test_missing_library<sz_sha256_state_update_best>);
    run_test_case("missing_library<sz_sha256_state_digest_best>", test_missing_library<sz_sha256_state_digest_best>);
    run_test_case("missing_library<sz_sha256_multistate_update_best>",
                  test_missing_library<sz_sha256_multistate_update_best>);
    run_test_case("missing_library<sz_sha256_multistate_digest_best>",
                  test_missing_library<sz_sha256_multistate_digest_best>);
    run_test_case("missing_library<sz_aes256_key_init_best>", test_missing_library<sz_aes256_key_init_best>);
    run_test_case("missing_library<sz_aes256_ctr_xor_best>", test_missing_library<sz_aes256_ctr_xor_best>);
    run_test_case("missing_library<sz_aes256_gcm_key_init_best>", test_missing_library<sz_aes256_gcm_key_init_best>);
    run_test_case("missing_library<sz_aes256_gcm_encrypt_best>", test_missing_library<sz_aes256_gcm_encrypt_best>);
    run_test_case("missing_library<sz_aes256_gcm_decrypt_best>", test_missing_library<sz_aes256_gcm_decrypt_best>);
    run_test_case("missing_library<sz_aes256_gcm_encryptor_init_best>",
                  test_missing_library<sz_aes256_gcm_encryptor_init_best>);
    run_test_case("missing_library<sz_aes256_gcm_encryptor_associate_best>",
                  test_missing_library<sz_aes256_gcm_encryptor_associate_best>);
    run_test_case("missing_library<sz_aes256_gcm_encryptor_update_best>",
                  test_missing_library<sz_aes256_gcm_encryptor_update_best>);
    run_test_case("missing_library<sz_aes256_gcm_encryptor_digest_best>",
                  test_missing_library<sz_aes256_gcm_encryptor_digest_best>);
    run_test_case("missing_library<sz_aes256_gcm_decryptor_init_best>",
                  test_missing_library<sz_aes256_gcm_decryptor_init_best>);
    run_test_case("missing_library<sz_aes256_gcm_decryptor_associate_best>",
                  test_missing_library<sz_aes256_gcm_decryptor_associate_best>);
    run_test_case("missing_library<sz_aes256_gcm_decryptor_update_unverified_best>",
                  test_missing_library<sz_aes256_gcm_decryptor_update_unverified_best>);
    run_test_case("missing_library<sz_aes256_gcm_decryptor_verify_best>",
                  test_missing_library<sz_aes256_gcm_decryptor_verify_best>);
    run_test_case("missing_library<sz_sort_order_best>", test_missing_library<sz_sort_order_best>);
    run_test_case("missing_library<sz_sort_uncased_order_best>", test_missing_library<sz_sort_uncased_order_best>);
    run_test_case("missing_library<sz_intersect_best>", test_missing_library<sz_intersect_best>);
    run_test_case("missing_library<sz_utf8_count_best>", test_missing_library<sz_utf8_count_best>);
    run_test_case("missing_library<sz_utf8_count_strings_best>", test_missing_library<sz_utf8_count_strings_best>);
    run_test_case("missing_library<sz_utf8_seek_best>", test_missing_library<sz_utf8_seek_best>);
    run_test_case("missing_library<sz_utf8_decode_best>", test_missing_library<sz_utf8_decode_best>);
    run_test_case("missing_library<sz_utf8_newlines_best>", test_missing_library<sz_utf8_newlines_best>);
    run_test_case("missing_library<sz_utf8_whitespaces_best>", test_missing_library<sz_utf8_whitespaces_best>);
    run_test_case("missing_library<sz_utf8_delimiters_best>", test_missing_library<sz_utf8_delimiters_best>);
    run_test_case("missing_library<sz_utf8_wordbreaks_best>", test_missing_library<sz_utf8_wordbreaks_best>);
    run_test_case("missing_library<sz_utf8_graphemes_best>", test_missing_library<sz_utf8_graphemes_best>);
    run_test_case("missing_library<sz_utf8_sentences_best>", test_missing_library<sz_utf8_sentences_best>);
    run_test_case("missing_library<sz_utf8_linebreaks_best>", test_missing_library<sz_utf8_linebreaks_best>);
    run_test_case("missing_library<sz_utf8_normalize_best>", test_missing_library<sz_utf8_normalize_best>);
    run_test_case("missing_library<sz_utf8_find_denormalized_best>",
                  test_missing_library<sz_utf8_find_denormalized_best>);
    run_test_case("missing_library<sz_utf8_uncased_fold_best>", test_missing_library<sz_utf8_uncased_fold_best>);
    run_test_case("missing_library<sz_utf8_uncased_needle_init_best>",
                  test_missing_library<sz_utf8_uncased_needle_init_best>);
    run_test_case("missing_library<sz_utf8_uncased_search_best>", test_missing_library<sz_utf8_uncased_search_best>);
    run_test_case("missing_library<sz_utf8_uncased_order_best>", test_missing_library<sz_utf8_uncased_order_best>);
    run_test_case("missing_library<sz_utf8_find_cased_best>", test_missing_library<sz_utf8_find_cased_best>);
#else
    run_test_case("device_unit", test_device_unit);
    run_test_case("arithmetic_unit", test_arithmetic_unit);
    run_test_case("strings_view_unit", test_strings_view_unit);
    run_test_case("strings_columns_unit", test_strings_columns_unit);
    run_test_case("allocator_unit", test_allocator_unit);
    run_test_case("byteset_unit", test_byteset_unit);

    run_test_case("hash_unit(sz_hash_best)", test_hash_unit);
    run_test_case("hash_all(sz_hash_best)", test_hash_all);
    run_test_case("hash_multiseed_all(sz_hash_multiseed_best)", test_hash_multiseed_all);
    run_test_case("hash_safety(sz_hash_best)", test_hash_safety);

    run_test_case("cipher_unit(sz_aes256_gcm_encrypt_best)", test_cipher_unit);
    run_test_case("cipher_safety(sz_aes256_gcm_encrypt_best)", test_cipher_safety);
    run_test_case("cipher_all(sz_aes256_gcm_encrypt_best)", test_cipher_all);

    run_test_case("sort_unit(sz_sort_order_best)", test_sort_unit);
    run_test_case("sort_equivalence(sz_sort_order_best)", test_sort_reference_equivalence);
    run_test_case("sort_all(sz_sort_order_best)", test_sort_all);
    run_test_case("sort_safety(sz_sort_order_best)", test_sort_safety);
    run_test_case("intersect_unit(sz_intersect_best)", test_intersect_unit);
    run_test_case("intersect_equivalence(sz_intersect_best)", test_intersect_equivalence);

    run_test_case("levenshtein_unit(sz_levenshtein_distances)", test_levenshtein_unit);
    run_test_case("levenshtein_all(sz_levenshtein_distances)", test_levenshtein_all);
    run_test_case("levenshtein_safety(sz_levenshtein_distances)", test_levenshtein_safety);
    run_test_case("ngrams_unit(sz_ngrams_overlaps)", test_ngrams_unit);
    run_test_case("ngrams_all(sz_ngrams_overlaps)", test_ngrams_all);
    run_test_case("ngrams_safety(sz_ngrams_overlaps)", test_ngrams_safety);
    run_test_case("substrings_unit(sz_substrings_search)", test_substrings_unit);
    run_test_case("substrings_all(sz_substrings_search)", test_substrings_all);
    run_test_case("substrings_safety(sz_substrings_search)", test_substrings_safety);
    run_test_case("regex_unit(sz_regex_search)", test_regex_unit);
    run_test_case("regex_all(sz_regex_search)", test_regex_all);
    run_test_case("regex_safety(sz_regex_search)", test_regex_safety);
    run_test_case("subdocuments_unit(sz_subdocuments_search)", test_subdocuments_unit);
    run_test_case("subdocuments_all(sz_subdocuments_search)", test_subdocuments_all);
    run_test_case("subdocuments_safety(sz_subdocuments_search)", test_subdocuments_safety);

    run_test_case("ascii_unit<sz::string_view_t>", test_ascii_unit<sz::string_view_t>);
    run_test_case("strings_unit(sz_strings_to_tape_best)", test_strings_unit);
    run_test_case("strings_all(sz_strings_to_tape_best)", test_strings_all);
    run_test_case("strings_safety(sz_strings_to_tape_best)", test_strings_safety);
    run_test_case("stl_reads_unit<std::string_view>", test_stl_reads_unit<std::string_view>);
    run_test_case("stl_reads_unit<std::string>", test_stl_reads_unit<std::string>);
    run_test_case("stl_reads_unit<sz::string_view_t>", test_stl_reads_unit<sz::string_view_t>);
    run_test_case("stl_updates_unit", test_stl_updates_unit);
    run_test_case("stl_conversions_unit", test_stl_conversions_unit);
    run_test_case("stl_containers_unit", test_stl_containers_unit);
    run_test_case("extensions_reads_unit<sz::string_view_t>", test_extensions_reads_unit<sz::string_view_t>);
    run_test_case("extensions_updates_unit", test_extensions_updates_unit);
    run_test_case("extensions_ranges_unit", test_extensions_ranges_unit);
    run_test_case("string_constructors_unit", test_string_constructors_unit);
    run_test_case("string_reserve_unit", test_string_reserve_unit);
    run_test_case("memory_stability_equivalence(1024)", test_memory_stability_equivalence, 1024);
    run_test_case("memory_stability_equivalence(14)", test_memory_stability_equivalence, 14);
    run_test_case("string_updates_equivalence(1024)", test_string_updates_equivalence, 1024);

    run_test_case("compare_unit(sz_equal_best)", test_compare_unit);
    run_test_case("find_unit(sz_find_best)", test_find_unit);
    run_test_case("find_all(sz_find_best)", test_find_all);
    run_test_case("find_safety(sz_find_best)", test_find_safety);
    run_test_case("lookup_equivalence(32, 16)", test_lookup_equivalence, 32, 16);
    run_test_case("find_equivalence(sz_find_best)", test_find_misaligned_equivalence);

    run_test_case("utf8_runes_unit(sz_utf8_decode_best)", [] {
        test_utf8_runes_unit();
        test_utf8_runes_scripts_unit();
    });
    run_test_case("utf8_runes_safety(sz_utf8_decode_best)", test_utf8_runes_safety);
    run_test_case("utf8_runes_all(sz_utf8_decode_best)", test_utf8_runes_all);
    run_test_case("utf8_tokens_unit(sz_utf8_newlines_best)", [] {
        test_utf8_tokens_unit();
        test_utf8_tokens_scripts_unit();
    });
    run_test_case("utf8_tokens_safety(sz_utf8_newlines_best)", test_utf8_tokens_safety);
    run_test_case("utf8_tokens_all(sz_utf8_newlines_best)", test_utf8_tokens_all);
    run_test_case("utf8_wordbreaks_unit(sz_utf8_wordbreaks_best)", test_utf8_wordbreaks_unit);
    run_test_case("utf8_wordbreaks_rules(sz_utf8_wordbreaks_best)", test_utf8_wordbreaks_rules);
    run_test_case("utf8_wordbreaks_safety(sz_utf8_wordbreaks_best)", test_utf8_wordbreaks_safety);
    run_test_case("utf8_wordbreaks_all(sz_utf8_wordbreaks_best)", test_utf8_wordbreaks_all);
    run_test_case("utf8_graphemes_unit(sz_utf8_graphemes_best)", test_utf8_graphemes_unit);
    run_test_case("utf8_graphemes_rules(sz_utf8_graphemes_best)", test_utf8_graphemes_rules);
    run_test_case("utf8_graphemes_safety(sz_utf8_graphemes_best)", test_utf8_graphemes_safety);
    run_test_case("utf8_graphemes_all(sz_utf8_graphemes_best)", test_utf8_graphemes_all);
    run_test_case("utf8_sentences_unit(sz_utf8_sentences_best)", test_utf8_sentences_unit);
    run_test_case("utf8_sentences_rules(sz_utf8_sentences_best)", test_utf8_sentences_rules);
    run_test_case("utf8_sentences_safety(sz_utf8_sentences_best)", test_utf8_sentences_safety);
    run_test_case("utf8_sentences_all(sz_utf8_sentences_best)", test_utf8_sentences_all);
    run_test_case("utf8_linebreaks_unit(sz_utf8_linebreaks_best)", test_utf8_linebreaks_unit);
    run_test_case("utf8_linebreaks_rules(sz_utf8_linebreaks_best)", test_utf8_linebreaks_rules);
    run_test_case("utf8_linebreaks_safety(sz_utf8_linebreaks_best)", test_utf8_linebreaks_safety);
    run_test_case("utf8_linebreaks_all(sz_utf8_linebreaks_best)", test_utf8_linebreaks_all);
    run_test_case("utf8_delimiters_unit(sz_utf8_delimiters_best)", test_utf8_delimiters_unit);
    run_test_case("utf8_delimiters_safety(sz_utf8_delimiters_best)", test_utf8_delimiters_safety);
    run_test_case("utf8_delimiters_all(sz_utf8_delimiters_best)", test_utf8_delimiters_all);

    run_test_case("utf8_normalize_unit(sz_utf8_normalize_best)", test_utf8_normalize_unit);
    run_test_case("utf8_normalize_safety(sz_utf8_normalize_best)", test_utf8_normalize_safety);
    run_test_case("utf8_normalize_all(sz_utf8_normalize_best)", test_utf8_normalize_all);
    run_test_case("utf8_uncased_unit(sz_utf8_uncased_search_best)", [] {
        test_utf8_uncased_unit();
        test_utf8_uncased_scripts_unit();
        test_utf8_uncased_regressions_unit();
    });
    run_test_case("utf8_uncased_all(sz_utf8_uncased_search_best)", test_utf8_uncased_all);
    run_test_case("utf8_uncased_safety(sz_utf8_uncased_search_best)", test_utf8_uncased_safety);
#endif // STRINGZILLA_HEADER_ONLY

    test_cross_serial();
    test_cross_x8664();
    test_cross_arm64();
    test_cross_riscv64();
    test_cross_loongarch64();
    test_cross_ppc64();
    test_cross_wasm();
    if constexpr (!STRINGZILLA_HEADER_ONLY) {
        for (device_selection_t device : devices) {
            print(device);
            switch (device.vendor) {
            case sz_cap_cuda_k: test_cross_cuda(device.ordinal); break;
            case sz_cap_rocm_k: test_cross_rocm(device.ordinal); break;
            case sz_cap_metal_k: test_cross_metal(device.ordinal); break;
            case sz_cap_cpus_k: break;
            }
        }
    }

    // A check outside every case, like a GPU suite's setup, fails the run without failing a case.
    int const exit_code = finish_test_run();
    // ctest hides passing output; the blank line keeps the next binary's header out of this list
    if (char const *summary_path = std::getenv("GITHUB_STEP_SUMMARY"))
        if (std::FILE *summary = std::fopen(summary_path, "a")) {
            std::fputc('\n', summary), print(probe_machine(), summary);
            fmt::println(summary, "- Cases: {} passed, {} failed, {} skipped", test_run.passed_cases,
                         test_run.failed_cases, test_run.skipped_cases);
            std::fclose(summary);
        }
    return exit_code;
}
