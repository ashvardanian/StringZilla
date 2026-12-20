/**
 *  @file test/cross_metal.cpp
 *  @author Ash Vardanian
 *  @date September 24, 2026
 *  @brief Metal kernels and dispatch points through the shared device suites.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp" // `expect_equal`, `device_selection_t`

#if STRINGZILLA_ARCH_METAL_
#include "cross_device.hpp" // `check_device_kernels_`, `device_kernels`
#endif

namespace ashvardanian::stringzilla::test {

void test_cross_metal(std::size_t ordinal) {
#if STRINGZILLA_ARCH_METAL_
    run_test_case("sz_capabilities_detected_metal", [&] {
        sz_size_t devices = 0;
        sz_capability_t reported = 0;
        expect_true(sz_count_devices_metal(&devices) == sz_success_k && devices != 0);
        void *const device = sz_metal_device_(ordinal);
        sz_size_t const apple7 = 1007; // `MTLGPUFamilyApple7`
        bool const runs_apple7 = ((signed char (*)(void *, SEL, sz_size_t))objc_msgSend)(
            device, sel_registerName("supportsFamily:"), apple7);
        sz_metal_do_(device, "release");
        sz_capability_t const tiers = runs_apple7 ? sz_cap_metal_k : 0;
        expect_true(sz_capabilities_detected_metal(ordinal, &reported) == sz_success_k && reported == tiers);
        expect_equal(sz_capabilities_detected_metal(devices, &reported), sz_missing_gpu_k);
    });
    device_selection_t const selected {sz::device_kind_t::metal_k, ordinal};
    if (!expect_equal(check_device(selected), sz_success_k)) return;
    stream_t stream(ordinal, sz_stream_init_metal, sz_stream_free_metal);
    device_backend_t runtime;
    runtime.selected = selected;
    runtime.stream = stream.handle;
    if (!expect_equal(sz_capabilities_detected_metal(ordinal, &runtime.capabilities), sz_success_k)) return;
    if (!(runtime.capabilities & sz_cap_metal_k)) {
        run_test_case("test_cross_metal", [] { return case_result_t::skipped("the device is below Apple7"); });
        return;
    }
    if (!expect_equal(sz_allocator_init_pinned_metal(&runtime.pinned), sz_success_k)) return;
    if (!expect_equal(sz_allocator_init_device_metal(&runtime.device), sz_success_k)) return;
    // Every device tape a case gathers is carved from one block, which the case rewinds when done.
    std::size_t const arena_bytes = (std::size_t)512 << 20;
    device_alloc<char> const arena_allocator(runtime.device, runtime.stream);
    std::unique_ptr<char, device_block_release_t> const arena_block(arena_allocator.allocate(arena_bytes),
                                                                    {arena_allocator, arena_bytes});
    if (!expect_true(arena_block != nullptr)) return;
    device_arena_t arena {arena_block.get(), arena_bytes, 0};
    runtime.arena = &arena;
    runtime.init = sz_stream_init_metal;
    runtime.free = sz_stream_free_metal;
    capability_gate_t const metal_gate(sz_cap_metal_k, runtime.capabilities);
    run_test_case("sz_allocator_init_device_best(sz_cap_metal_k)", metal_gate, [&] {
        sz_allocator_t device {};
        if (!expect_equal(sz_allocator_init_device_best(&device, sz_cap_metal_k), sz_success_k)) return;
        void *const refused = device.allocate(1, device.handle, nullptr);
        expect_true(refused == nullptr);
        if (refused) device.free(refused, 1, device.handle, nullptr);
        void *const device_block = device.allocate(1, device.handle, runtime.stream);
        if (expect_true(device_block != nullptr)) device.free(device_block, 1, device.handle, nullptr);

        sz_allocator_t pinned {};
        if (!expect_equal(sz_allocator_init_pinned_best(&pinned, sz_cap_metal_k), sz_success_k)) return;
        void *const pinned_block = pinned.allocate(1, pinned.handle, nullptr);
        if (expect_true(pinned_block != nullptr)) pinned.free(pinned_block, 1, pinned.handle, nullptr);
    });
#if STRINGZILLA_TARGET_METAL
    device_kernels const metal {
        "metal",
        runtime,
        sz_levenshtein_distances_metal,
        sz_ngrams_overlaps_metal,
        sz_ngrams_sketches_metal,
        sz_substrings_contains_metal,
        sz_substrings_counts_metal,
        sz_substrings_find_metal,
        sz_substrings_replace_metal,
        sz_substrings_bm25_scores_metal,
        sz_regex_contains_metal,
        sz_regex_counts_metal,
        sz_regex_find_metal,
        sz_regex_replace_metal,
        sz_regex_extract_metal,
        sz_subdocuments_contains_metal,
        sz_subdocuments_counts_metal,
        sz_subdocuments_find_metal,
        sz_utf8_uncased_fold_metal,
        sz_utf8_norm_metal,
        nullptr,
        nullptr,
        sz_levenshtein_engine_init_metal,
        sz_levenshtein_distances_workspace_metal,
        sz_ngrams_engine_init_metal,
        sz_ngrams_overlaps_workspace_metal,
        sz_ngrams_sketches_workspace_metal,
        sz_substrings_engine_init_metal,
        sz_substrings_workspace_metal,
        sz_regex_engine_init_metal,
        sz_regex_workspace_metal,
        sz_subdocuments_engine_init_metal,
        sz_subdocuments_workspace_metal,
    };
    check_device_kernels_(metal_gate, metal);
    strings_backend_t const strings_metal {"metal",
                                           sz_strings_to_tape_metal,
                                           sz_strings_to_rows_metal,
                                           sz_strings_escape_metal,
                                           sz_strings_unescape_metal,
                                           sz_strings_lookup_metal,
                                           sz_strings_normalize_metal};
    check_device_strings_(metal_gate, runtime, strings_metal);
#endif
    test_cross_dispatch_device(runtime, nullptr, nullptr);
#else
    sz_unused_(ordinal);
#endif
}

} // namespace ashvardanian::stringzilla::test
