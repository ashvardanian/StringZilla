/**
 *  @file test/family_selection.cpp
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief Public-ABI checks of a library leaving families out through @c STRINGZILLA_FAMILIES.
 *
 *  A build leaving families out registers this test alone, as the family suites and kernel
 *  cross-checks call the tier kernels it drops.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstring> // `std::strstr`

#include "stringzilla/stringzilla.h" // `sz_cap_cpus_k`, `sz_status_t`

#include "harness.hpp" // `start_test_run`, `run_test_case`, `finish_test_run`

using namespace ashvardanian::stringzilla::test;

/** A kept family's dispatch point and finder succeed, a left-out one's answer -23. */
static void test_find_byte_selection() {
    char const haystack[] = "selection";
    sz_cptr_t const poison = haystack + 1;
    sz_cptr_t match = poison;
    sz_status_t const found = sz_find_byte_best(haystack, sizeof(haystack) - 1, "c", &match, sz_cap_cpus_k, nullptr);
    // Outputs start non-empty, so a finder that refuses without clearing them is caught
    sz_kernel_punned_t const seed = reinterpret_cast<sz_kernel_punned_t>(&test_find_byte_selection);
    sz_kernel_punned_t kernel = seed;
    sz_capability_t capability = sz_cap_serial_k;
    sz_status_t const finder = sz_find_kernel_punned(sz_kernel_find_byte_k, sz_cap_cpus_k, &kernel, &capability);
    if (STRINGZILLA_FAMILY_FIND) {
        expect_true(found == sz_success_k && match == haystack + 4);
        expect_true(finder == sz_success_k && kernel && (capability & sz_cap_cpus_k));
        kernel = seed, capability = sz_cap_serial_k;
        expect_true(sz_find_kernel_punned(sz_kernel_find_byte_k, 0, &kernel, &capability) == sz_missing_kernel_k);
        expect_true(!kernel && !capability);
    }
    else {
        expect_true(found == sz_unsupported_k && (match == poison || match == nullptr));
        expect_true(finder == sz_unsupported_k && !kernel && !capability);
    }
}

/** The finder answers @c sz_unsupported_k for a left-out engine family, clearing both outputs. */
static void test_levenshtein_selection() {
    sz_kernel_punned_t kernel = reinterpret_cast<sz_kernel_punned_t>(&test_levenshtein_selection);
    sz_capability_t capability = sz_cap_serial_k;
    sz_status_t const finder = sz_find_kernel_punned(sz_kernel_levenshtein_distances_k, sz_cap_cpus_k, &kernel,
                                                     &capability);
    if (STRINGZILLA_FAMILY_LEVENSHTEIN) expect_true(finder == sz_success_k || finder == sz_missing_kernel_k);
    else expect_true(finder == sz_unsupported_k && !kernel && !capability);
}

/** @c sz_status_name names the status a left-out family answers. */
static void test_unsupported_name() { expect_true(std::strstr(sz_status_name(sz_unsupported_k), "family") != nullptr); }

int main(int argc, char **argv) {
    start_test_run(argc, argv);
    run_test_case("test_find_byte_selection", test_find_byte_selection);
    run_test_case("test_levenshtein_selection", test_levenshtein_selection);
    run_test_case("test_unsupported_name", test_unsupported_name);
    return finish_test_run();
}
