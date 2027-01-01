/**
 *  @file test/cross_cuda.cu
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief GPU engine checks - the CUDA kernels by name, and the dispatching entry points.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp" // `device_backend_t`, `expect_equal`

#if STRINGZILLA_ARCH_CUDA_
#include <atomic>    // `std::atomic`
#include <chrono>    // `std::chrono::milliseconds`
#include <semaphore> // `std::binary_semaphore`
#include <thread>    // `std::this_thread::sleep_for`

#include "cross_device.hpp" // `device_kernels`, `check_device_regex_`
#endif

namespace ashvardanian::stringzilla::test {

void test_cross_cuda(std::size_t ordinal) {
#if STRINGZILLA_ARCH_CUDA_
    run_test_case("sz_capabilities_detected_cuda", [&] {
        sz_size_t devices = 0;
        sz_capability_t reported = 0;
        int major = 0;
        expect_true(sz_count_devices_cuda(&devices) == sz_success_k && devices != 0);
        expect_equal(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, (int)ordinal), cudaSuccess);
        sz_capability_t const tiers = sz_cap_cuda_k | (major >= 8 ? sz_cap_ampere_k : 0) |
                                      (major >= 9 ? sz_cap_hopper_k : 0) | (major >= 10 ? sz_cap_blackwell_k : 0);
        expect_true(sz_capabilities_detected_cuda(ordinal, &reported) == sz_success_k && reported == tiers);
        expect_equal(sz_capabilities_detected_cuda(devices, &reported), sz_missing_gpu_k);
        // The runtime loads a unit's probe kernel where one of that unit's codes runs here.
        sz_capability_t const held = sz_cap_cuda_k | sz_cap_ampere_k * STRINGZILLA_TARGET_AMPERE |
                                     sz_cap_hopper_k * STRINGZILLA_TARGET_HOPPER |
                                     sz_cap_blackwell_k * STRINGZILLA_TARGET_BLACKWELL;
        expect_true(sz_capabilities_compiled_cuda(ordinal, &reported) == sz_success_k && reported == (tiers & held));
        expect_equal(sz_capabilities_compiled_cuda(devices, &reported), sz_missing_gpu_k);
    });
    device_selection_t const selected {sz_cap_cuda_k, ordinal};
    if (!expect_equal(check_device(selected), sz_success_k)) return;
    stream_t stream(ordinal, sz_stream_init_cuda, sz_stream_free_cuda);
    device_backend_t runtime;
    runtime.selected = selected;
    runtime.stream = stream.handle;
    if (!expect_equal(sz_capabilities_detected_cuda(ordinal, &runtime.capabilities), sz_success_k)) return;
    if (!expect_equal(sz_allocator_init_pinned_cuda(&runtime.pinned), sz_success_k)) return;
    if (!expect_equal(sz_allocator_init_device_cuda(&runtime.device), sz_success_k)) return;
    // Every device tape a case gathers is carved from one block, which the case rewinds when done.
    std::size_t const arena_bytes = (std::size_t)512 << 20;
    device_policy_allocator<char> const arena_allocator(runtime.device, runtime.stream);
    std::unique_ptr<char, device_block_release_t> const arena_block(arena_allocator.allocate(arena_bytes),
                                                                    {arena_allocator, arena_bytes});
    if (!expect_true(arena_block != nullptr)) return;
    join_(runtime, runtime.stream); // The cases write the block from other streams too
    device_arena_t arena {arena_block.get(), arena_bytes, 0};
    runtime.arena = &arena;
    runtime.init = sz_stream_init_cuda;
    runtime.free = sz_stream_free_cuda;
    run_test_case("sz_stream_adopt_cuda", [&] {
        int caller = 0;
        if (!expect_equal(cudaGetDevice(&caller), cudaSuccess)) return;
        if (!expect_equal(cudaSetDevice((int)ordinal), cudaSuccess)) return;
        cudaStream_t queue = nullptr;
        if (expect_equal(cudaStreamCreate(&queue), cudaSuccess)) {
            check_stream_adopt_(runtime, queue, sz_stream_adopt_cuda);
            check_stream_adopt_(runtime, nullptr, sz_stream_adopt_cuda);
            {
                auto const [wrapped, adopt_status] = cuda_stream_t::adopt(ordinal, queue);
                expect_equal(adopt_status, status_t::success_k);
                expect_true(wrapped.get() && (wrapped.capabilities() & sz_cap_cuda_k));
                expect_equal(cuda_stream_t::adopt(STRINGZILLA_SIZE_MAX, queue).status, status_t::missing_gpu_k);
            }
            cudaGraph_t graph = nullptr;
            sz_stream_t adopted = nullptr;
            expect_equal(cudaStreamBeginCapture(queue, cudaStreamCaptureModeRelaxed), cudaSuccess);
            expect_equal(sz_stream_adopt_cuda(ordinal, queue, &adopted), sz_device_code_mismatch_k);
            expect_equal(sz_stream_adopt_cuda(ordinal, nullptr, &adopted), sz_device_code_mismatch_k);
            expect_true(adopted == nullptr);
            if (expect_equal(cudaStreamEndCapture(queue, &graph), cudaSuccess))
                expect_equal(cudaGraphDestroy(graph), cudaSuccess);
            expect_equal(cudaMemsetAsync(runtime.arena->block, 0, 1, queue), cudaSuccess);
            expect_equal(cudaStreamSynchronize(queue), cudaSuccess);
            expect_equal(cudaStreamDestroy(queue), cudaSuccess);
        }
        expect_equal(cudaSetDevice(caller), cudaSuccess);
    });
    // Freed without a stream, a block waits for its own device, whichever device is current. Freed
    // with one, it waits for the work there, also on another device, unless it queues behind it.
    run_test_case("sz_allocator_init_unified_cuda", [&] {
        sz_allocator_t unified {};
        sz_size_t devices = 0;
        sz_stream_t elsewhere = nullptr;
        if (!expect_equal(sz_allocator_init_unified_cuda(&unified), sz_success_k)) return;
        if (!expect_equal(sz_count_devices_cuda(&devices), sz_success_k)) return;
        int const next = (int)((ordinal + 1) % devices);
        if (!expect_equal(sz_stream_init_cuda((sz_size_t)next, &elsewhere), sz_success_k)) return;
        with_adopted_queue_(runtime, [&](cudaStream_t queue, sz_stream_t adopted) {
            auto const finish_late = [](void *finished) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                static_cast<std::atomic<bool> *>(finished)->store(true);
            };
            auto const check_free_waits = [&](sz_allocator_t const &policy, sz_stream_t allocated, sz_stream_t freed) {
                std::atomic<bool> finished {false};
                int current = -1;
                expect_equal(cudaSetDevice((int)ordinal), cudaSuccess);
                void *const block = policy.allocate(1, policy.handle, allocated);
                expect_equal(cudaLaunchHostFunc(queue, finish_late, &finished), cudaSuccess);
                expect_equal(cudaSetDevice(next), cudaSuccess);
                policy.free(block, 1, policy.handle, freed);
                expect_true(finished.load());
                expect_true(cudaGetDevice(&current) == cudaSuccess && current == next);
                expect_equal(cudaStreamSynchronize(queue), cudaSuccess);
            };
            for (sz_allocator_t const &policy : {runtime.device, runtime.pinned, unified})
                check_free_waits(policy, runtime.stream, nullptr);
            for (sz_allocator_t const &policy : {runtime.pinned, unified}) check_free_waits(policy, elsewhere, adopted);
            if (devices > 1) check_free_waits(runtime.device, elsewhere, adopted);
        });
        sz_stream_free_cuda(elsewhere);
    });
    // A device block, like an engine's copy, frees behind the stream it is given without waiting,
    // while a host callback holds that stream.
    run_test_case("device_policy_allocator", [&] {
        with_adopted_queue_(runtime, [&](cudaStream_t held, sz_stream_t stream) {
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
            expect_equal(cudaLaunchHostFunc(held, hold, &freed), cudaSuccess);
            allocator.deallocate(block, 1);
            sz_levenshtein_engine_free(&engine, stream);
            expect_equal(cudaStreamQuery(held), cudaErrorNotReady);
            freed.release();
            expect_equal(cudaStreamSynchronize(held), cudaSuccess);
        });
    });
    // While a stream captures a graph, its device refuses to wait, which spoils the capture. That
    // keeps only the device block, and naming another stream avoids that wait.
    run_test_case("sz_allocator_init_pinned_cuda", [&] {
        with_adopted_queue_(runtime, [&](cudaStream_t captured, sz_stream_t) {
            auto const check_free_in_capture = [&](sz_allocator_t const &policy, sz_stream_t stream,
                                                   cudaMemoryType left) {
                void *const block = policy.allocate(1, policy.handle, runtime.stream);
                cudaPointerAttributes attributes {};
                cudaGraph_t graph = nullptr;
                expect_equal(cudaStreamBeginCapture(captured, cudaStreamCaptureModeRelaxed), cudaSuccess);
                policy.free(block, 1, policy.handle, stream);
                expect_equal(cudaStreamEndCapture(captured, &graph) == cudaSuccess, stream != nullptr);
                if (graph) expect_equal(cudaGraphDestroy(graph), cudaSuccess);
                expect_equal(cudaPointerGetAttributes(&attributes, block), cudaSuccess);
                expect_equal(attributes.type, left);
                if (left == cudaMemoryTypeDevice) policy.free(block, 1, policy.handle, runtime.stream);
            };
            check_free_in_capture(runtime.pinned, runtime.stream, cudaMemoryTypeUnregistered);
            check_free_in_capture(runtime.pinned, nullptr, cudaMemoryTypeUnregistered);
            check_free_in_capture(runtime.device, nullptr, cudaMemoryTypeDevice);
        });
    });
    // A graph records the free of a block allocated during its capture, as its second launch is
    // refused while the block of the first one lives.
    run_test_case("sz_allocator_init_device_cuda", [&] {
        with_adopted_queue_(runtime, [&](cudaStream_t captured, sz_stream_t stream) {
            sz_allocator_t const &policy = runtime.device;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t executable = nullptr;
            expect_equal(cudaStreamBeginCapture(captured, cudaStreamCaptureModeGlobal), cudaSuccess);
            void *const block = policy.allocate(1, policy.handle, stream);
            expect_equal(cudaMemsetAsync(block, 0, 1, captured), cudaSuccess);
            policy.free(block, 1, policy.handle, stream);
            if (!expect_equal(cudaStreamEndCapture(captured, &graph), cudaSuccess)) return;
            if (expect_equal(cudaGraphInstantiate(&executable, graph, 0), cudaSuccess)) {
                expect_equal(cudaGraphLaunch(executable, captured), cudaSuccess);
                expect_equal(cudaGraphLaunch(executable, captured), cudaSuccess);
                expect_equal(cudaStreamSynchronize(captured), cudaSuccess);
                expect_equal(cudaGraphExecDestroy(executable), cudaSuccess);
            }
            expect_equal(cudaGraphDestroy(graph), cudaSuccess);
        });
    });
    // Each tier's table builds its engines through that tier's own init, as a verb runs the kernel
    // of the capability its engine records.
#if STRINGZILLA_TARGET_CUDA
    device_kernels const cuda {
        "cuda",
        runtime,
        sz_levenshtein_distances_cuda,
        sz_ngrams_overlaps_cuda,
        sz_ngrams_sketches_cuda,
        sz_substrings_contains_cuda,
        sz_substrings_counts_cuda,
        sz_substrings_search_cuda,
        sz_substrings_replace_cuda,
        sz_substrings_bm25_scores_cuda,
        sz_regex_contains_cuda,
        sz_regex_counts_cuda,
        sz_regex_search_cuda,
        sz_regex_replace_cuda,
        sz_regex_extract_cuda,
        sz_subdocuments_contains_cuda,
        sz_subdocuments_counts_cuda,
        sz_subdocuments_search_cuda,
        sz_utf8_uncased_fold_cuda,
        sz_utf8_normalize_cuda,
        sz_sha256_multistate_update_cuda,
        sz_sha256_multistate_digest_cuda,
        sz_levenshtein_engine_init_cuda,
        sz_levenshtein_distances_workspace_cuda,
        sz_ngrams_engine_init_cuda,
        sz_ngrams_overlaps_workspace_cuda,
        sz_ngrams_sketches_workspace_cuda,
        sz_substrings_engine_init_cuda,
        sz_substrings_workspace_cuda,
        sz_regex_engine_init_cuda,
        sz_regex_workspace_cuda,
        sz_subdocuments_engine_init_cuda,
        sz_subdocuments_workspace_cuda,
    };
    capability_gate_t const cuda_gate(sz_cap_cuda_k, runtime.capabilities);
    check_device_levenshtein_(cuda_gate, cuda, "sz_levenshtein_distances_cuda");
    check_device_ngrams_(cuda_gate, cuda, "sz_ngrams_overlaps_cuda");
    check_device_substrings_(cuda_gate, cuda, "sz_substrings_search_cuda");
    check_device_regex_(cuda_gate, cuda, "sz_regex_search_cuda");
    check_device_subdocuments_(cuda_gate, cuda, "sz_subdocuments_search_cuda");
    check_device_utf8_uncased_(cuda_gate, cuda, "sz_utf8_uncased_fold_cuda");
    check_device_utf8_normalize_(cuda_gate, cuda, "sz_utf8_normalize_cuda");
    check_device_sha256_multistate_(cuda_gate, cuda, "sz_sha256_multistate_update_cuda");
    strings_backend_t const strings_cuda {"cuda",
                                          sz_strings_to_tape_cuda,
                                          sz_strings_to_rows_cuda,
                                          sz_strings_escape_cuda,
                                          sz_strings_unescape_cuda,
                                          sz_strings_lookup_cuda,
                                          sz_strings_normalize_cuda};
    check_device_strings_<sz_cap_cuda_k>(cuda_gate, runtime, strings_cuda, "sz_strings_to_tape_cuda");
#endif
#if STRINGZILLA_TARGET_AMPERE
    device_kernels const ampere {
        "ampere",
        runtime,
        sz_levenshtein_distances_ampere,
        sz_ngrams_overlaps_ampere,
        sz_ngrams_sketches_ampere,
        sz_substrings_contains_ampere,
        sz_substrings_counts_ampere,
        sz_substrings_search_ampere,
        sz_substrings_replace_ampere,
        sz_substrings_bm25_scores_ampere,
        sz_regex_contains_ampere,
        sz_regex_counts_ampere,
        sz_regex_search_ampere,
        sz_regex_replace_ampere,
        sz_regex_extract_ampere,
        sz_subdocuments_contains_ampere,
        sz_subdocuments_counts_ampere,
        sz_subdocuments_search_ampere,
        sz_utf8_uncased_fold_cuda,
        sz_utf8_normalize_cuda,
        sz_sha256_multistate_update_cuda,
        sz_sha256_multistate_digest_cuda,
        sz_levenshtein_engine_init_ampere,
        sz_levenshtein_distances_workspace_ampere,
        sz_ngrams_engine_init_ampere,
        sz_ngrams_overlaps_workspace_ampere,
        sz_ngrams_sketches_workspace_ampere,
        sz_substrings_engine_init_ampere,
        sz_substrings_workspace_ampere,
        sz_regex_engine_init_ampere,
        sz_regex_workspace_ampere,
        sz_subdocuments_engine_init_ampere,
        sz_subdocuments_workspace_ampere,
    };
    capability_gate_t const ampere_gate(sz_cap_ampere_k, runtime.capabilities);
    check_device_levenshtein_(ampere_gate, ampere, "sz_levenshtein_distances_ampere");
    check_device_ngrams_(ampere_gate, ampere, "sz_ngrams_overlaps_ampere");
    check_device_substrings_(ampere_gate, ampere, "sz_substrings_search_ampere");
    check_device_regex_(ampere_gate, ampere, "sz_regex_search_ampere");
    check_device_subdocuments_(ampere_gate, ampere, "sz_subdocuments_search_ampere");
#endif
#if STRINGZILLA_TARGET_HOPPER
    device_kernels const hopper {
        "hopper",
        runtime,
        sz_levenshtein_distances_cuda,
        sz_ngrams_overlaps_cuda,
        sz_ngrams_sketches_cuda,
        sz_substrings_contains_hopper,
        sz_substrings_counts_hopper,
        sz_substrings_search_hopper,
        sz_substrings_replace_hopper,
        sz_substrings_bm25_scores_hopper,
        sz_regex_contains_hopper,
        sz_regex_counts_hopper,
        sz_regex_search_hopper,
        sz_regex_replace_hopper,
        sz_regex_extract_hopper,
        sz_subdocuments_contains_hopper,
        sz_subdocuments_counts_hopper,
        sz_subdocuments_search_hopper,
        sz_utf8_uncased_fold_cuda,
        sz_utf8_normalize_cuda,
        sz_sha256_multistate_update_cuda,
        sz_sha256_multistate_digest_cuda,
        sz_levenshtein_engine_init_cuda,
        sz_levenshtein_distances_workspace_cuda,
        sz_ngrams_engine_init_cuda,
        sz_ngrams_overlaps_workspace_cuda,
        sz_ngrams_sketches_workspace_cuda,
        sz_substrings_engine_init_hopper,
        sz_substrings_workspace_hopper,
        sz_regex_engine_init_hopper,
        sz_regex_workspace_hopper,
        sz_subdocuments_engine_init_hopper,
        sz_subdocuments_workspace_hopper,
    };
    capability_gate_t const hopper_gate(sz_cap_hopper_k, runtime.capabilities);
    check_device_substrings_(hopper_gate, hopper, "sz_substrings_search_hopper");
    check_device_regex_(hopper_gate, hopper, "sz_regex_search_hopper");
    check_device_subdocuments_(hopper_gate, hopper, "sz_subdocuments_search_hopper");
#endif
#if STRINGZILLA_TARGET_BLACKWELL
    device_kernels const blackwell {
        "blackwell",
        runtime,
        sz_levenshtein_distances_blackwell,
        sz_ngrams_overlaps_blackwell,
        sz_ngrams_sketches_blackwell,
        sz_substrings_contains_cuda,
        sz_substrings_counts_cuda,
        sz_substrings_search_cuda,
        sz_substrings_replace_cuda,
        sz_substrings_bm25_scores_cuda,
        sz_regex_contains_cuda,
        sz_regex_counts_cuda,
        sz_regex_search_cuda,
        sz_regex_replace_cuda,
        sz_regex_extract_cuda,
        sz_subdocuments_contains_cuda,
        sz_subdocuments_counts_cuda,
        sz_subdocuments_search_cuda,
        sz_utf8_uncased_fold_cuda,
        sz_utf8_normalize_cuda,
        sz_sha256_multistate_update_cuda,
        sz_sha256_multistate_digest_cuda,
        sz_levenshtein_engine_init_blackwell,
        sz_levenshtein_distances_workspace_blackwell,
        sz_ngrams_engine_init_blackwell,
        sz_ngrams_overlaps_workspace_blackwell,
        sz_ngrams_sketches_workspace_blackwell,
        sz_substrings_engine_init_cuda,
        sz_substrings_workspace_cuda,
        sz_regex_engine_init_cuda,
        sz_regex_workspace_cuda,
        sz_subdocuments_engine_init_cuda,
        sz_subdocuments_workspace_cuda,
    };
    capability_gate_t const blackwell_gate(sz_cap_blackwell_k, runtime.capabilities);
    check_device_levenshtein_(blackwell_gate, blackwell, "sz_levenshtein_distances_blackwell");
    check_device_ngrams_(blackwell_gate, blackwell, "sz_ngrams_overlaps_blackwell");
#endif
    test_cross_dispatch_device(runtime, "cuda");
#else
    sz_unused_(ordinal);
#endif
}

} // namespace ashvardanian::stringzilla::test
