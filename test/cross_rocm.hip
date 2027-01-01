/**
 *  @file test/cross_rocm.hip
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief GPU engine checks - the ROCm kernels by name, and the dispatching entry points.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp" // `device_backend_t`, `expect_equal`

#if STRINGZILLA_ARCH_ROCM_
#include <hip/hip_runtime.h> // `hipGetDeviceProperties`, `hipDeviceProp_t`

#include <atomic>    // `std::atomic`
#include <chrono>    // `std::chrono::milliseconds`
#include <semaphore> // `std::binary_semaphore`
#include <thread>    // `std::this_thread::sleep_for`

#include "cross_device.hpp" // `device_kernels`, `check_device_regex_`
#endif

namespace ashvardanian::stringzilla::test {

void test_cross_rocm(std::size_t ordinal) {
#if STRINGZILLA_ARCH_ROCM_
    run_test_case("sz_capabilities_detected_rocm", [&] {
        sz_size_t devices = 0;
        sz_capability_t reported = 0;
        hipDeviceProp_t properties;
        expect_true(sz_count_devices_rocm(&devices) == sz_success_k && devices != 0);
        expect_equal(hipGetDeviceProperties(&properties, (int)ordinal), hipSuccess);
        std::string_view const architecture = properties.gcnArchName;
        bool const runs_cdna3 = architecture.starts_with("gfx942");
        bool const runs_cdna4 = architecture.starts_with("gfx950");
        bool const runs_cdna5 = architecture.starts_with("gfx1250") || architecture.starts_with("gfx1251");
        sz_capability_t const tiers = sz_cap_rocm_k | (runs_cdna3 ? sz_cap_cdna3_k : 0) |
                                      (runs_cdna4 ? sz_cap_cdna4_k : 0) | (runs_cdna5 ? sz_cap_cdna5_k : 0);
        expect_true(sz_capabilities_detected_rocm(ordinal, &reported) == sz_success_k && reported == tiers);
        expect_equal(sz_capabilities_detected_rocm(devices, &reported), sz_missing_gpu_k);
    });
    device_selection_t const selected {sz_cap_rocm_k, ordinal};
    if (!expect_equal(check_device(selected), sz_success_k)) return;
    stream_t stream(ordinal, sz_stream_init_rocm, sz_stream_free_rocm);
    device_backend_t runtime;
    runtime.selected = selected;
    runtime.stream = stream.handle;
    if (!expect_equal(sz_capabilities_detected_rocm(ordinal, &runtime.capabilities), sz_success_k)) return;
    if (!expect_equal(sz_allocator_init_pinned_rocm(&runtime.pinned), sz_success_k)) return;
    if (!expect_equal(sz_allocator_init_device_rocm(&runtime.device), sz_success_k)) return;
    // Every device tape a case gathers is carved from one block, which the case rewinds when done.
    std::size_t const arena_bytes = (std::size_t)512 << 20;
    device_policy_allocator<char> const arena_allocator(runtime.device, runtime.stream);
    std::unique_ptr<char, device_block_release_t> const arena_block(arena_allocator.allocate(arena_bytes),
                                                                    {arena_allocator, arena_bytes});
    if (!expect_true(arena_block != nullptr)) return;
    join_(runtime, runtime.stream); // The cases write the block from other streams too
    device_arena_t arena {arena_block.get(), arena_bytes, 0};
    runtime.arena = &arena;
    runtime.init = sz_stream_init_rocm;
    runtime.free = sz_stream_free_rocm;
    run_test_case("sz_stream_adopt_rocm", [&] {
        int caller = 0;
        if (!expect_equal(hipGetDevice(&caller), hipSuccess)) return;
        if (!expect_equal(hipSetDevice((int)ordinal), hipSuccess)) return;
        hipStream_t queue = nullptr;
        if (expect_equal(hipStreamCreate(&queue), hipSuccess)) {
            check_stream_adopt_(runtime, queue, sz_stream_adopt_rocm);
            check_stream_adopt_(runtime, nullptr, sz_stream_adopt_rocm);
            {
                auto const [wrapped, adopt_status] = hip_stream_t::adopt(ordinal, queue);
                expect_equal(adopt_status, status_t::success_k);
                expect_true(wrapped.get() && (wrapped.capabilities() & sz_cap_rocm_k));
                expect_equal(hip_stream_t::adopt(STRINGZILLA_SIZE_MAX, queue).status, status_t::missing_gpu_k);
            }
            hipGraph_t graph = nullptr;
            sz_stream_t adopted = nullptr;
            expect_equal(hipStreamBeginCapture(queue, hipStreamCaptureModeRelaxed), hipSuccess);
            expect_equal(sz_stream_adopt_rocm(ordinal, queue, &adopted), sz_device_code_mismatch_k);
            expect_equal(sz_stream_adopt_rocm(ordinal, nullptr, &adopted), sz_device_code_mismatch_k);
            expect_true(adopted == nullptr);
            if (expect_equal(hipStreamEndCapture(queue, &graph), hipSuccess))
                expect_equal(hipGraphDestroy(graph), hipSuccess);
            expect_equal(hipMemsetAsync(runtime.arena->block, 0, 1, queue), hipSuccess);
            expect_equal(hipStreamSynchronize(queue), hipSuccess);
            expect_equal(hipStreamDestroy(queue), hipSuccess);
        }
        expect_equal(hipSetDevice(caller), hipSuccess);
    });
    // Freed without a stream, a block waits for its own device, whichever device is current. Freed
    // with one, it waits for the work there, also on another device, unless it queues behind it.
    run_test_case("sz_allocator_init_unified_rocm", [&] {
        sz_allocator_t unified {};
        sz_size_t devices = 0;
        sz_stream_t elsewhere = nullptr;
        if (!expect_equal(sz_allocator_init_unified_rocm(&unified), sz_success_k)) return;
        if (!expect_equal(sz_count_devices_rocm(&devices), sz_success_k)) return;
        int const next = (int)((ordinal + 1) % devices);
        if (!expect_equal(sz_stream_init_rocm((sz_size_t)next, &elsewhere), sz_success_k)) return;
        with_adopted_queue_(runtime, [&](hipStream_t queue, sz_stream_t adopted) {
            auto const finish_late = [](void *finished) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                static_cast<std::atomic<bool> *>(finished)->store(true);
            };
            auto const check_free_waits = [&](sz_allocator_t const &policy, sz_stream_t allocated, sz_stream_t freed) {
                std::atomic<bool> finished {false};
                int current = -1;
                expect_equal(hipSetDevice((int)ordinal), hipSuccess);
                void *const block = policy.allocate(1, policy.handle, allocated);
                expect_equal(hipLaunchHostFunc(queue, finish_late, &finished), hipSuccess);
                expect_equal(hipSetDevice(next), hipSuccess);
                policy.free(block, 1, policy.handle, freed);
                expect_true(finished.load());
                expect_true(hipGetDevice(&current) == hipSuccess && current == next);
                expect_equal(hipStreamSynchronize(queue), hipSuccess);
            };
            for (sz_allocator_t const &policy : {runtime.device, runtime.pinned, unified})
                check_free_waits(policy, runtime.stream, nullptr);
            for (sz_allocator_t const &policy : {runtime.pinned, unified}) check_free_waits(policy, elsewhere, adopted);
            if (devices > 1) check_free_waits(runtime.device, elsewhere, adopted);
        });
        sz_stream_free_rocm(elsewhere);
    });
    // A device block, like an engine's copy, frees behind the stream it is given without waiting,
    // while a host callback holds that stream.
    run_test_case("device_policy_allocator", [&] {
        with_adopted_queue_(runtime, [&](hipStream_t held, sz_stream_t stream) {
            device_policy_allocator<char> const allocator(runtime.device, stream);
            char *const block = allocator.allocate(1);
            std::vector<std::string> const words {"kitten"};
            sz_strings_view_t const queries = strings_from_(words);
            handle_checked_heap_t heap;
            sz_levenshtein_engine_t engine {};
            expect_equal(sz_levenshtein_engine_init(&engine, &queries, sz_levenshtein_bytes_k, &heap.allocator,
                                                    runtime.capabilities, stream),
                         sz_success_k);
            expect_true(engine.tables.device != nullptr);
            std::binary_semaphore freed {0};
            auto const hold = [](void *gate) {
                static_cast<std::binary_semaphore *>(gate)->try_acquire_for(std::chrono::seconds(10));
            };
            expect_equal(hipLaunchHostFunc(held, hold, &freed), hipSuccess);
            allocator.deallocate(block, 1);
            sz_levenshtein_engine_free(&engine, stream);
            expect_equal(hipStreamQuery(held), hipErrorNotReady);
            freed.release();
            expect_equal(hipStreamSynchronize(held), hipSuccess);
        });
    });
    // While a stream captures a graph, its device may refuse to wait. That keeps only the device
    // block, and naming another stream avoids that wait.
    run_test_case("sz_allocator_init_pinned_rocm", [&] {
        with_adopted_queue_(runtime, [&](hipStream_t captured, sz_stream_t) {
            hipGraph_t probed = nullptr;
            expect_equal(hipStreamBeginCapture(captured, hipStreamCaptureModeRelaxed), hipSuccess);
            bool const refuses = hipDeviceSynchronize() != hipSuccess;
            if (hipStreamEndCapture(captured, &probed) == hipSuccess) expect_equal(hipGraphDestroy(probed), hipSuccess);
            auto const check_free_in_capture = [&](sz_allocator_t const &policy, sz_stream_t stream,
                                                   hipMemoryType left) {
                void *const block = policy.allocate(1, policy.handle, runtime.stream);
                hipPointerAttribute_t attributes {};
                hipGraph_t graph = nullptr;
                expect_equal(hipStreamBeginCapture(captured, hipStreamCaptureModeRelaxed), hipSuccess);
                policy.free(block, 1, policy.handle, stream);
                bool const ended = hipStreamEndCapture(captured, &graph) == hipSuccess;
                expect_equal(ended, stream != nullptr || !refuses);
                if (ended) expect_equal(hipGraphDestroy(graph), hipSuccess);
                if (hipPointerGetAttributes(&attributes, block) != hipSuccess)
                    attributes.type = hipMemoryTypeUnregistered;
                expect_equal(attributes.type, left);
                if (left == hipMemoryTypeDevice) policy.free(block, 1, policy.handle, runtime.stream);
            };
            check_free_in_capture(runtime.pinned, runtime.stream, hipMemoryTypeUnregistered);
            check_free_in_capture(runtime.pinned, nullptr, hipMemoryTypeUnregistered);
            if (refuses) check_free_in_capture(runtime.device, nullptr, hipMemoryTypeDevice);
        });
    });
    // A graph records the free of a block allocated during its capture, as its second launch is
    // refused while the block of the first one lives.
    run_test_case("sz_allocator_init_device_rocm", [&] {
        with_adopted_queue_(runtime, [&](hipStream_t captured, sz_stream_t stream) {
            sz_allocator_t const &policy = runtime.device;
            hipGraph_t graph = nullptr;
            hipGraphExec_t executable = nullptr;
            expect_equal(hipStreamBeginCapture(captured, hipStreamCaptureModeGlobal), hipSuccess);
            void *const block = policy.allocate(1, policy.handle, stream);
            expect_equal(hipMemsetAsync(block, 0, 1, captured), hipSuccess);
            policy.free(block, 1, policy.handle, stream);
            if (!expect_equal(hipStreamEndCapture(captured, &graph), hipSuccess)) return;
            if (expect_equal(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), hipSuccess)) {
                expect_equal(hipGraphLaunch(executable, captured), hipSuccess);
                expect_equal(hipGraphLaunch(executable, captured), hipSuccess);
                expect_equal(hipStreamSynchronize(captured), hipSuccess);
                expect_equal(hipGraphExecDestroy(executable), hipSuccess);
            }
            expect_equal(hipGraphDestroy(graph), hipSuccess);
        });
    });
    // Each tier's table builds its engines through that tier's own init, as a verb runs the kernel
    // of the capability its engine records.
#if STRINGZILLA_TARGET_ROCM
    device_kernels const rocm {
        "rocm",
        runtime,
        sz_levenshtein_distances_rocm,
        sz_ngrams_overlaps_rocm,
        sz_ngrams_sketches_rocm,
        sz_substrings_contains_rocm,
        sz_substrings_counts_rocm,
        sz_substrings_search_rocm,
        sz_substrings_replace_rocm,
        sz_substrings_bm25_scores_rocm,
        sz_regex_contains_rocm,
        sz_regex_counts_rocm,
        sz_regex_search_rocm,
        sz_regex_replace_rocm,
        sz_regex_extract_rocm,
        sz_subdocuments_contains_rocm,
        sz_subdocuments_counts_rocm,
        sz_subdocuments_search_rocm,
        sz_utf8_uncased_fold_rocm,
        sz_utf8_normalize_rocm,
        sz_sha256_multistate_update_rocm,
        sz_sha256_multistate_digest_rocm,
        sz_levenshtein_engine_init_rocm,
        sz_levenshtein_distances_workspace_rocm,
        sz_ngrams_engine_init_rocm,
        sz_ngrams_overlaps_workspace_rocm,
        sz_ngrams_sketches_workspace_rocm,
        sz_substrings_engine_init_rocm,
        sz_substrings_workspace_rocm,
        sz_regex_engine_init_rocm,
        sz_regex_workspace_rocm,
        sz_subdocuments_engine_init_rocm,
        sz_subdocuments_workspace_rocm,
    };
    capability_gate_t const rocm_gate(sz_cap_rocm_k, runtime.capabilities);
    check_device_levenshtein_(rocm_gate, rocm, "sz_levenshtein_distances_rocm");
    check_device_ngrams_(rocm_gate, rocm, "sz_ngrams_overlaps_rocm");
    check_device_substrings_(rocm_gate, rocm, "sz_substrings_search_rocm");
    check_device_regex_(rocm_gate, rocm, "sz_regex_search_rocm");
    check_device_subdocuments_(rocm_gate, rocm, "sz_subdocuments_search_rocm");
    check_device_utf8_uncased_(rocm_gate, rocm, "sz_utf8_uncased_fold_rocm");
    check_device_utf8_normalize_(rocm_gate, rocm, "sz_utf8_normalize_rocm");
    check_device_sha256_multistate_(rocm_gate, rocm, "sz_sha256_multistate_update_rocm");
    strings_backend_t const strings_rocm {"rocm",
                                          sz_strings_to_tape_rocm,
                                          sz_strings_to_rows_rocm,
                                          sz_strings_escape_rocm,
                                          sz_strings_unescape_rocm,
                                          sz_strings_lookup_rocm,
                                          sz_strings_normalize_rocm};
    check_device_strings_<sz_cap_rocm_k>(rocm_gate, runtime, strings_rocm, "sz_strings_to_tape_rocm");
#endif
#if STRINGZILLA_TARGET_CDNA3
    device_kernels const cdna3 {
        "cdna3",
        runtime,
        sz_levenshtein_distances_cdna3,
        sz_ngrams_overlaps_cdna3,
        sz_ngrams_sketches_cdna3,
        sz_substrings_contains_rocm,
        sz_substrings_counts_rocm,
        sz_substrings_search_rocm,
        sz_substrings_replace_rocm,
        sz_substrings_bm25_scores_rocm,
        sz_regex_contains_rocm,
        sz_regex_counts_rocm,
        sz_regex_search_rocm,
        sz_regex_replace_rocm,
        sz_regex_extract_rocm,
        sz_subdocuments_contains_rocm,
        sz_subdocuments_counts_rocm,
        sz_subdocuments_search_rocm,
        sz_utf8_uncased_fold_rocm,
        sz_utf8_normalize_rocm,
        sz_sha256_multistate_update_rocm,
        sz_sha256_multistate_digest_rocm,
        sz_levenshtein_engine_init_cdna3,
        sz_levenshtein_distances_workspace_cdna3,
        sz_ngrams_engine_init_cdna3,
        sz_ngrams_overlaps_workspace_cdna3,
        sz_ngrams_sketches_workspace_cdna3,
        sz_substrings_engine_init_rocm,
        sz_substrings_workspace_rocm,
        sz_regex_engine_init_rocm,
        sz_regex_workspace_rocm,
        sz_subdocuments_engine_init_rocm,
        sz_subdocuments_workspace_rocm,
    };
    capability_gate_t const cdna3_gate(sz_cap_cdna3_k, runtime.capabilities);
    check_device_levenshtein_(cdna3_gate, cdna3, "sz_levenshtein_distances_cdna3");
    check_device_ngrams_(cdna3_gate, cdna3, "sz_ngrams_overlaps_cdna3");
#endif
#if STRINGZILLA_TARGET_CDNA4
    device_kernels const cdna4 {
        "cdna4",
        runtime,
        sz_levenshtein_distances_cdna4,
        sz_ngrams_overlaps_cdna4,
        sz_ngrams_sketches_cdna4,
        sz_substrings_contains_rocm,
        sz_substrings_counts_rocm,
        sz_substrings_search_rocm,
        sz_substrings_replace_rocm,
        sz_substrings_bm25_scores_rocm,
        sz_regex_contains_rocm,
        sz_regex_counts_rocm,
        sz_regex_search_rocm,
        sz_regex_replace_rocm,
        sz_regex_extract_rocm,
        sz_subdocuments_contains_rocm,
        sz_subdocuments_counts_rocm,
        sz_subdocuments_search_rocm,
        sz_utf8_uncased_fold_rocm,
        sz_utf8_normalize_rocm,
        sz_sha256_multistate_update_rocm,
        sz_sha256_multistate_digest_rocm,
        sz_levenshtein_engine_init_cdna4,
        sz_levenshtein_distances_workspace_cdna4,
        sz_ngrams_engine_init_cdna4,
        sz_ngrams_overlaps_workspace_cdna4,
        sz_ngrams_sketches_workspace_cdna4,
        sz_substrings_engine_init_rocm,
        sz_substrings_workspace_rocm,
        sz_regex_engine_init_rocm,
        sz_regex_workspace_rocm,
        sz_subdocuments_engine_init_rocm,
        sz_subdocuments_workspace_rocm,
    };
    capability_gate_t const cdna4_gate(sz_cap_cdna4_k, runtime.capabilities);
    check_device_levenshtein_(cdna4_gate, cdna4, "sz_levenshtein_distances_cdna4");
    check_device_ngrams_(cdna4_gate, cdna4, "sz_ngrams_overlaps_cdna4");
#endif
#if STRINGZILLA_TARGET_CDNA5
    device_kernels const cdna5 {
        "cdna5",
        runtime,
        sz_levenshtein_distances_cdna5,
        sz_ngrams_overlaps_cdna5,
        sz_ngrams_sketches_cdna5,
        sz_substrings_contains_rocm,
        sz_substrings_counts_rocm,
        sz_substrings_search_rocm,
        sz_substrings_replace_rocm,
        sz_substrings_bm25_scores_rocm,
        sz_regex_contains_rocm,
        sz_regex_counts_rocm,
        sz_regex_search_rocm,
        sz_regex_replace_rocm,
        sz_regex_extract_rocm,
        sz_subdocuments_contains_rocm,
        sz_subdocuments_counts_rocm,
        sz_subdocuments_search_rocm,
        sz_utf8_uncased_fold_rocm,
        sz_utf8_normalize_rocm,
        sz_sha256_multistate_update_rocm,
        sz_sha256_multistate_digest_rocm,
        sz_levenshtein_engine_init_cdna5,
        sz_levenshtein_distances_workspace_cdna5,
        sz_ngrams_engine_init_cdna5,
        sz_ngrams_overlaps_workspace_cdna5,
        sz_ngrams_sketches_workspace_cdna5,
        sz_substrings_engine_init_rocm,
        sz_substrings_workspace_rocm,
        sz_regex_engine_init_rocm,
        sz_regex_workspace_rocm,
        sz_subdocuments_engine_init_rocm,
        sz_subdocuments_workspace_rocm,
    };
    capability_gate_t const cdna5_gate(sz_cap_cdna5_k, runtime.capabilities);
    check_device_levenshtein_(cdna5_gate, cdna5, "sz_levenshtein_distances_cdna5");
    check_device_ngrams_(cdna5_gate, cdna5, "sz_ngrams_overlaps_cdna5");
#endif
    test_cross_dispatch_device(runtime, "rocm");
#else
    sz_unused_(ordinal);
#endif
}

} // namespace ashvardanian::stringzilla::test
