/**
 *  @file test/cross_metal.cpp
 *  @author Ash Vardanian
 *  @date September 24, 2026
 *  @brief Metal kernels and dispatch points through the shared device suites.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp" // `expect_equal`, `device_selection_t`

#if STRINGZILLA_ARCH_METAL_
#include "cross_device.hpp" // `check_device_regex_`, `device_kernels`
#endif

namespace ashvardanian::stringzilla::test {

void test_cross_metal(std::size_t ordinal) {
#if STRINGZILLA_ARCH_METAL_
    run_test_case("sz_capabilities_detected_metal", [&] {
        sz_size_t devices = 0;
        sz_capability_t reported = 0;
        expect_true(sz_count_devices_metal(&devices) == sz_success_k && devices != 0);
        void *const device = sz_metal_device_(ordinal);
        bool const runs_apple7 = ((signed char (*)(void *, SEL, sz_size_t))objc_msgSend)(
            device, sel_registerName("supportsFamily:"), (sz_size_t)sz_metal_family_apple7_k);
        sz_metal_do_(device, "release");
        sz_capability_t const tiers = runs_apple7 ? sz_cap_metal_k : 0;
        expect_true(sz_capabilities_detected_metal(ordinal, &reported) == sz_success_k && reported == tiers);
        expect_equal(sz_capabilities_detected_metal(devices, &reported), sz_missing_gpu_k);
    });
    device_selection_t const selected {sz_cap_metal_k, ordinal};
    if (!expect_equal(check_device(selected), sz_success_k)) return;
    stream_t stream(ordinal, sz_stream_init_metal, sz_stream_free_metal);
    device_backend_t runtime;
    runtime.selected = selected;
    runtime.stream = stream.handle;
    if (!expect_equal(sz_capabilities_detected_metal(ordinal, &runtime.capabilities), sz_success_k)) return;
    if (!(runtime.capabilities & sz_cap_metal_k)) {
        run_test_case("cross_metal", [] { return case_result_t::skipped("the device is below Apple7"); });
        return;
    }
    if (!expect_equal(sz_allocator_init_pinned_metal(&runtime.pinned), sz_success_k)) return;
    if (!expect_equal(sz_allocator_init_device_metal(&runtime.device), sz_success_k)) return;
    // Every device tape a case gathers is carved from one block, which the case rewinds when done.
    std::size_t const arena_bytes = (std::size_t)512 << 20;
    device_policy_allocator<char> const arena_allocator(runtime.device, runtime.stream);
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
    run_test_case("sz_stream_adopt_metal", metal_gate, [&] {
        void *const device = sz_metal_device_(ordinal);
        void *const queue = sz_metal_get_(device, "newCommandQueue");
        sz_metal_do_(device, "release");
        if (!expect_true(queue != nullptr)) return;
        check_stream_adopt_(runtime, queue, sz_stream_adopt_metal);
        check_stream_adopt_(runtime, nullptr, sz_stream_adopt_metal);
        void *const pool = objc_autoreleasePoolPush();
        void *const commands = sz_metal_get_(queue, "commandBuffer");
        sz_metal_do_(commands, "commit");
        sz_metal_do_(commands, "waitUntilCompleted");
        expect_equal(sz_metal_count_(commands, "status"), (sz_size_t)sz_metal_commands_completed_k);
        objc_autoreleasePoolPop(pool);
        sz_metal_do_(queue, "release");
    });
    run_test_case("sz_stream_synchronize_metal", metal_gate, [&] {
        std::string_view const text = "a queue can release completed copies before the next join";
        pinned_vector<char> const source = copied_vector({text.begin(), text.end()}, pinned_allocator_<char>(runtime));
        pinned_vector<char> target = filled_vector(text.size(), '#', pinned_allocator_<char>(runtime));
        sz_stream_metal_t_ *const record = sz_stream_record_metal_(runtime.stream);
        expect_equal(sz_memory_copy_metal(target.data(), source.data(), text.size(), runtime.stream), sz_success_k);
        sz_size_t const capacity = record->commands_capacity;
        for (sz_size_t index = 1; index < capacity; ++index)
            expect_equal(sz_memory_copy_metal(target.data(), source.data(), text.size(), runtime.stream), sz_success_k);
        if (record->commands_count) sz_metal_do_(record->commands[record->commands_count - 1], "waitUntilCompleted");
        expect_equal(sz_memory_copy_metal(target.data(), source.data(), text.size(), runtime.stream), sz_success_k);
        expect_equal(record->commands_count, 1u);
        expect_equal(record->commands_capacity, capacity);

        // Hold a join's snapshot open after a failed command has left the tracking array.
        record->commands_status = sz_device_code_mismatch_k;
        ++record->commands_waiters;
        for (sz_size_t index = 0; index != capacity; ++index)
            expect_equal(sz_memory_copy_metal(target.data(), source.data(), text.size(), runtime.stream), sz_success_k);
        expect_true(record->commands_capacity > capacity);
        expect_equal(sz_stream_synchronize_metal(runtime.stream), sz_device_code_mismatch_k);
        --record->commands_waiters;
        expect_equal(sz_stream_synchronize_metal(runtime.stream), sz_device_code_mismatch_k);
        expect_equal(sz_memory_copy_metal(target.data(), source.data(), text.size(), runtime.stream), sz_success_k);
        expect_equal(sz_stream_synchronize_metal(runtime.stream), sz_success_k);
        expect_true(std::equal(target.begin(), target.end(), text.begin()));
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
        sz_substrings_search_metal,
        sz_substrings_replace_metal,
        sz_substrings_bm25_scores_metal,
        sz_regex_contains_metal,
        sz_regex_counts_metal,
        sz_regex_search_metal,
        sz_regex_replace_metal,
        sz_regex_extract_metal,
        sz_subdocuments_contains_metal,
        sz_subdocuments_counts_metal,
        sz_subdocuments_search_metal,
        sz_utf8_uncased_fold_metal,
        sz_utf8_normalize_metal,
        sz_sha256_multistate_update_metal,
        sz_sha256_multistate_digest_metal,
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
    run_test_case("ngrams_equivalence(sz_ngrams_sketches_metal)", metal_gate,
                  with_rewound_arena_(runtime, [&](split_mix_generator_t &generator) {
                      sz_metal_call_t const call {sz_stream_record_metal_(runtime.stream), nullptr, nullptr};
                      // Using over half the memory leaves room for one SIMD group.
                      sz_size_t const bytes = sz_metal_count_(call.record->state->device, "maxThreadgroupMemoryLength");
                      sz_size_t const slots = bytes / (2 * sizeof(sz_u32_t)) + 1;
                      sz_size_t const groups = sz_resident_groups_metal_(&call, 32);
                      std::vector<sz_size_t> const widths {5, 8};
                      std::vector<std::size_t> lengths = ngrams_sketches_lengths_(groups + 1);
                      // Both rows of the first group hash, so the second clears the first.
                      lengths.front() = 8 * widths.back(), lengths.back() = widths.back();
                      ngrams_sketches_corpus_t corpus(runtime, generator, lengths, slots);
                      check_ngrams_sketches_device_round_(metal, corpus, widths);
                  }));
    check_device_levenshtein_(metal_gate, metal, "sz_levenshtein_distances_metal");
    check_device_ngrams_(metal_gate, metal, "sz_ngrams_overlaps_metal");
    check_device_substrings_(metal_gate, metal, "sz_substrings_search_metal");
    check_device_regex_(metal_gate, metal, "sz_regex_search_metal");
    check_device_subdocuments_(metal_gate, metal, "sz_subdocuments_search_metal");
    check_device_utf8_uncased_(metal_gate, metal, "sz_utf8_uncased_fold_metal");
    check_device_utf8_normalize_(metal_gate, metal, "sz_utf8_normalize_metal");
    check_device_sha256_multistate_(metal_gate, metal, "sz_sha256_multistate_update_metal");
    strings_backend_t const strings_metal {"metal",
                                           sz_strings_to_tape_metal,
                                           sz_strings_to_rows_metal,
                                           sz_strings_escape_metal,
                                           sz_strings_unescape_metal,
                                           sz_strings_lookup_metal,
                                           sz_strings_normalize_metal};
    check_device_strings_<sz_cap_metal_k>(metal_gate, runtime, strings_metal, "sz_strings_to_tape_metal");
#endif
    test_cross_dispatch_device(runtime, "metal");
#else
    sz_unused_(ordinal);
#endif
}

} // namespace ashvardanian::stringzilla::test
