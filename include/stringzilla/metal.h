/**
 *  @file include/stringzilla/metal.h
 *  @author Ash Vardanian
 *  @date September 24, 2026
 *  @brief Core types on an Apple GPU: the library's state per device, the unified memory both sides
 *      address, and the calls every Metal family encodes, the twin of <tt>types.cuh</tt>.
 *
 *  A stream is a record of @c sz_stream_init_metal or @c sz_stream_adopt_metal: its
 *  @c id<MTLCommandQueue> and the command buffers committed to it. What every stream of a device
 *  shares, as a CUDA primary context is shared, is one @c sz_device_metal_t_ associated with the
 *  @c id<MTLDevice> itself: the compiled pipelines and a registry of every shared buffer the
 *  allocators handed out, sorted by host address. A null stream stands for the CPU, which every
 *  Metal call refuses.
 *
 *  A shared buffer's host address is never its GPU address, so a kernel gets every block it reads
 *  as a buffer of its own, at the offset @c sz_metal_resolve_ finds in the registry. A block
 *  points inside itself by host address, which the kernel turns into its own against the host
 *  address the block was bound at. No block points into another, which is why kernels read tapes.
 *
 *  Encoders live on each call's stack, so any number of threads may encode into any queues; the
 *  device state's lock guards the registry and the pipelines, and each stream's lock guards its
 *  pending command buffers.
 *
 *  Written in C, as every GPU header in this library is. Metal's API is Objective-C, reached
 *  through @c objc_msgSend cast to each call's exact prototype, so no translation unit here needs
 *  an Objective-C compiler.
 *
 *  @sa include/stringzilla/types.cuh
 *  @sa include/stringzilla/types.metal
 */
#ifndef STRINGZILLA_METAL_H_
#define STRINGZILLA_METAL_H_

#include "stringzilla/types.h"          // `sz_size_t`
#include "stringzilla/capabilities.h"   // `sz_cap_metal_k`, `sz_count_devices_metal`
#include "stringzilla/compare/serial.h" // `sz_equal_serial_`

#if STRINGZILLA_ARCH_METAL_
#include <TargetConditionals.h> // `TARGET_OS_OSX`
#include <objc/message.h>       // `objc_msgSend`
#include <objc/objc-sync.h>     // `objc_sync_enter`, `objc_sync_exit`
#include <objc/runtime.h>       // `sel_registerName`, `objc_getClass`, `objc_setAssociatedObject`
#include <os/lock.h>            // `os_unfair_lock`
#include <stdlib.h>             // `realloc`, `free`
#if TARGET_OS_OSX
#include <CoreFoundation/CoreFoundation.h> // `CFNumberGetValue`
#include <IOKit/IOKitLib.h>                // `IORegistryEntrySearchCFProperty`
#endif

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Runtime

/** A launch extent, laid out as @c MTLSize so it passes to Metal by value. */
typedef struct {
    sz_size_t width, height, depth;
} sz_metal_size_t;

void *MTLCreateSystemDefaultDevice(void);
#if TARGET_OS_OSX
void *MTLCopyAllDevices(void);
#endif
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *pool);

STRINGZILLA_INLINE void *sz_metal_get_(void *object, char const *selector) {
    return ((void *(*)(void *, SEL))objc_msgSend)(object, sel_registerName(selector));
}
STRINGZILLA_INLINE void sz_metal_do_(void *object, char const *selector) {
    ((void (*)(void *, SEL))objc_msgSend)(object, sel_registerName(selector));
}
STRINGZILLA_INLINE sz_size_t sz_metal_count_(void *object, char const *selector) {
    return ((sz_size_t (*)(void *, SEL))objc_msgSend)(object, sel_registerName(selector));
}
STRINGZILLA_INLINE void *sz_metal_string_(char const *text) {
    return ((void *(*)(void *, SEL, char const *))objc_msgSend)((void *)objc_getClass("NSString"),
                                                                sel_registerName("stringWithUTF8String:"), text);
}

/** How many Metal devices the system lists: every GPU on macOS, the default one elsewhere. */
STRINGZILLA_INLINE sz_size_t sz_metal_list_devices_(void) {
#if TARGET_OS_OSX
    void *const devices = MTLCopyAllDevices();
    if (!devices) return 0;
    sz_size_t const count = sz_metal_count_(devices, "count");
    sz_metal_do_(devices, "release");
    return count;
#else
    void *const device = MTLCreateSystemDefaultDevice();
    if (!device) return 0;
    sz_metal_do_(device, "release");
    return 1;
#endif
}

/** The system's Metal device at @p ordinal, retained for the caller to release, or null. */
STRINGZILLA_INLINE void *sz_metal_device_(sz_size_t ordinal) {
#if TARGET_OS_OSX
    void *const devices = MTLCopyAllDevices();
    if (!devices) return STRINGZILLA_NULL;
    void *device = STRINGZILLA_NULL;
    if (ordinal < sz_metal_count_(devices, "count")) {
        device = ((void *(*)(void *, SEL, sz_size_t))objc_msgSend)(devices, sel_registerName("objectAtIndex:"),
                                                                   ordinal);
        sz_metal_do_(device, "retain");
    }
    sz_metal_do_(devices, "release");
    return device;
#else
    return ordinal == 0 ? MTLCreateSystemDefaultDevice() : STRINGZILLA_NULL;
#endif
}

#pragma endregion Runtime

#pragma region Context

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

/** The MSL prelude every family library is compiled behind, ahead of the family's own source. */
static char const sz_metal_prelude_source[] = {
#embed "stringzilla/types.metal"
    , 0};
#pragma clang diagnostic pop

typedef struct {
    char const *name;
    void *library, *pipeline;
} sz_metal_pipeline_t;

typedef struct {
    char const *source;
    void *library;
} sz_metal_library_t;

/** One block of the allocators, all of whose kinds are shared buffers. */
typedef struct sz_metal_block_t {

    /** The @c id<MTLBuffer> in shared storage. */
    void *buffer;

    /** Its contents, the address every host pointer into it falls inside. */
    char *host;

    /** Bytes the allocation asked for. */
    sz_size_t bytes;

} sz_metal_block_t;

/** What every stream of one Metal device shares: the blocks the allocators handed out, the
 *  compiled libraries and the pipelines. It lives in an @c NSMutableData associated with the
 *  @c id<MTLDevice>, so the runtime keeps it exactly as long as the device. */
typedef struct sz_device_metal_t_ {

    /** The @c id<MTLDevice> this state is associated with, not retained by it. */
    void *device;

    /** Guards every member below. */
    os_unfair_lock lock;

    /** Every live block of the device, sorted by host address. */
    sz_metal_block_t *blocks;
    sz_size_t blocks_count, blocks_capacity;

    /** The @c id<MTLLibrary> per family source, keyed by the source text. */
    sz_metal_library_t *libraries;
    sz_size_t libraries_count, libraries_capacity;

    /** Every pipeline built so far. */
    sz_metal_pipeline_t *pipelines;
    sz_size_t pipelines_count, pipelines_capacity;

    /** GPU cores, from IORegistry's "gpu-core-count", else @ref sz_cores_min_metal_k. */
    sz_size_t cores;
} sz_device_metal_t_;

/** A stream this library made or adopted. */
typedef struct sz_stream_metal_t_ {
    /** The @c id<MTLCommandQueue>, which keeps its device alive. */
    void *queue;

    /** The state of the queue's device, shared with its other streams. */
    sz_device_metal_t_ *state;

    /** Guards the command buffers below. */
    os_unfair_lock commands_lock;

    /** Committed command buffers not yet removed after completion, in order. */
    void **commands;
    sz_size_t commands_count, commands_capacity;

    /** Joins still reading the statuses, and how many leading buffers they found completed. */
    sz_size_t commands_waiters, commands_drained;

    /** Status of completed commands released before the next join. */
    sz_status_t commands_status;
} sz_stream_metal_t_;

/** Where a host pointer lies for a kernel: the buffer holding it and its offset there. */
typedef struct sz_metal_bound_t {
    void *buffer;
    sz_size_t offset;
} sz_metal_bound_t;

/** One call's encoding state, on its caller's stack. */
typedef struct sz_metal_call_t {

    /** The stream the call encodes into. */
    sz_stream_metal_t_ *record;

    /** The retained command buffer and compute encoder. */
    void *commands, *encoder;
} sz_metal_call_t;

/** The key the device state is associated under: a selector, unique per name across the process,
 *  so every unit of a header-only build finds the same state. */
STRINGZILLA_INLINE void const *sz_device_key_metal_(void) {
    return (void const *)sel_registerName("sz_device_metal_t_");
}

/** The state already associated with @p device, or null. */
STRINGZILLA_INLINE sz_device_metal_t_ *sz_device_find_metal_(void *device) {
    // An atomic association's getter autoreleases; the device itself keeps the data alive.
    void *const pool = objc_autoreleasePoolPush();
    void *const data = objc_getAssociatedObject((id)device, sz_device_key_metal_());
    sz_device_metal_t_ *const state = data ? (sz_device_metal_t_ *)sz_metal_get_(data, "mutableBytes")
                                           : STRINGZILLA_NULL;
    objc_autoreleasePoolPop(pool);
    return state;
}

/** The fewest cores of any Apple GPU that runs Metal 3, the A13's. */
enum { sz_cores_min_metal_k = 4 };

/** The Metal enum values these headers pass and compare, as Metal's @c MTLResource.h,
 *  @c MTLCommandBuffer.h and @c MTLDevice.h declare them; a C header cannot include those. */
enum {

    /** @c MTLResourceStorageModeShift: the bit where @c MTLResourceOptions keeps a storage mode. */
    sz_metal_storage_shift_k = 4,

    /** @c MTLResourceStorageModeShared: pages both the host and the device address. */
    sz_metal_storage_shared_k = 0 << sz_metal_storage_shift_k,

    /** @c MTLResourceStorageModePrivate, @c MTLStorageModePrivate shifted: memory only the device
     *  addresses. */
    sz_metal_storage_private_k = 2 << sz_metal_storage_shift_k,

    /** @c MTLCommandBufferStatusCompleted, after which a status only moves on to an error. */
    sz_metal_commands_completed_k = 4,

    /** @c MTLGPUFamilyApple7, the first GPU family whose SIMD-group functions the kernels call. */
    sz_metal_family_apple7_k = 1007,
};

/** The GPU cores of @p device from the IORegistry, else @ref sz_cores_min_metal_k, as off macOS. */
STRINGZILLA_INLINE sz_size_t sz_cores_metal_(void *device) {
#if TARGET_OS_OSX
    io_service_t const service = IOServiceGetMatchingService(
        0, IORegistryEntryIDMatching((uint64_t)sz_metal_count_(device, "registryID")));
    if (!service) return sz_cores_min_metal_k;
    CFTypeRef const count = IORegistryEntrySearchCFProperty(service, kIOServicePlane, CFSTR("gpu-core-count"),
                                                            kCFAllocatorDefault,
                                                            kIORegistryIterateRecursively | kIORegistryIterateParents);
    IOObjectRelease(service);
    long long cores = 0;
    if (count && CFGetTypeID(count) == CFNumberGetTypeID())
        CFNumberGetValue((CFNumberRef)count, kCFNumberLongLongType, &cores);
    if (count) CFRelease(count);
    return cores > 0 ? (sz_size_t)cores : sz_cores_min_metal_k;
#else
    sz_unused_(device);
    return sz_cores_min_metal_k;
#endif
}

/** The state of @p device, made and associated with it by the first stream on it, under the
 *  device's own monitor so two first streams cannot each attach one. @return The state, or null. */
STRINGZILLA_INLINE sz_device_metal_t_ *sz_device_state_metal_(void *device) {
    sz_device_metal_t_ *state;
    objc_sync_enter((id)device);
    state = sz_device_find_metal_(device);
    if (!state) {
        // Zeroed bytes: zero is `OS_UNFAIR_LOCK_INIT` and every registry starts empty.
        void *const data = ((void *(*)(void *, SEL, sz_size_t))objc_msgSend)(
            sz_metal_get_((void *)objc_getClass("NSMutableData"), "alloc"), sel_registerName("initWithLength:"),
            sizeof(sz_device_metal_t_));
        if (data) {
            state = (sz_device_metal_t_ *)sz_metal_get_(data, "mutableBytes");
            state->device = device;
            state->cores = sz_cores_metal_(device);
            objc_setAssociatedObject((id)device, sz_device_key_metal_(), (id)data, OBJC_ASSOCIATION_RETAIN);
            sz_metal_do_(data, "release");
        }
    }
    objc_sync_exit((id)device);
    return state;
}

/** The Metal record @p stream names, or null for a null stream. */
STRINGZILLA_INLINE sz_stream_metal_t_ *sz_stream_record_metal_(sz_stream_t stream) {
    return (sz_stream_metal_t_ *)stream;
}

/**
 *  @brief Opens one call and compute encoder on the queue of the record @p stream.
 *  @return @c sz_success_k, or @c sz_missing_gpu_k for a null stream.
 */
STRINGZILLA_INLINE sz_status_t sz_device_enter_metal_(sz_stream_t stream, sz_metal_call_t *call) {
    call->commands = STRINGZILLA_NULL, call->encoder = STRINGZILLA_NULL;
    call->record = sz_stream_record_metal_(stream);
    if (!call->record) return sz_missing_gpu_k;
    void *const pool = objc_autoreleasePoolPush();
    call->commands = sz_metal_get_(sz_metal_get_(call->record->queue, "commandBuffer"), "retain");
    if (call->commands) call->encoder = sz_metal_get_(sz_metal_get_(call->commands, "computeCommandEncoder"), "retain");
    objc_autoreleasePoolPop(pool);
    if (!call->encoder) {
        if (call->commands) sz_metal_do_(call->commands, "release");
        call->commands = STRINGZILLA_NULL;
        return sz_device_code_mismatch_k;
    }
    return sz_success_k;
}

/** How many registered blocks start at or before @p address, which is also where a block starting
 *  there belongs. Called under the lock. */
STRINGZILLA_INLINE sz_size_t sz_metal_blocks_upto_(sz_device_metal_t_ const *state, char const *address) {
    sz_size_t low = 0, high = state->blocks_count;
    while (low < high) {
        sz_size_t const middle = low + (high - low) / 2;
        if ((sz_size_t)state->blocks[middle].host <= (sz_size_t)address) low = middle + 1;
        else high = middle;
    }
    return low;
}

/**
 *  @brief Finds the block holding the @p bytes at @p pointer, as a kernel reaches no other memory.
 *  @return Whether one registered block holds them all, with @p bound set when it does.
 */
STRINGZILLA_INLINE sz_bool_t sz_metal_resolve_(sz_stream_metal_t_ *record, void const *pointer, sz_size_t bytes,
                                               sz_metal_bound_t *bound) {
    sz_device_metal_t_ *const state = record->state;
    char const *const address = (char const *)pointer;
    sz_bool_t found = sz_false_k;
    os_unfair_lock_lock(&state->lock);
    sz_size_t const upto = sz_metal_blocks_upto_(state, address);
    if (upto) {
        sz_metal_block_t const *const block = state->blocks + upto - 1;
        sz_size_t const offset = (sz_size_t)address - (sz_size_t)block->host;
        if (offset <= block->bytes && bytes <= block->bytes - offset)
            bound->buffer = block->buffer, bound->offset = offset, found = sz_true_k;
    }
    os_unfair_lock_unlock(&state->lock);
    return found;
}

STRINGZILLA_INLINE void *sz_metal_reserve_(void *items, sz_size_t count, sz_size_t *capacity, sz_size_t size) {
    if (count < *capacity) return items;
    if (*capacity > ((sz_size_t)-1) / 2) return STRINGZILLA_NULL;
    sz_size_t const grown_capacity = *capacity ? *capacity * 2 : 16;
    if (!size || grown_capacity > ((sz_size_t)-1) / size) return STRINGZILLA_NULL;
    void *const grown = realloc(items, grown_capacity * size);
    if (grown) *capacity = grown_capacity;
    return grown;
}

STRINGZILLA_INLINE sz_bool_t sz_metal_resolve_call_(sz_metal_call_t *call, void const *pointer, sz_size_t bytes,
                                                    sz_metal_bound_t *bound) {
    sz_device_metal_t_ *const state = call->record->state;
    sz_bool_t found = sz_false_k;
    os_unfair_lock_lock(&state->lock);
    sz_size_t const upto = sz_metal_blocks_upto_(state, (char const *)pointer);
    sz_metal_block_t const *const block = upto ? state->blocks + upto - 1 : STRINGZILLA_NULL;
    sz_size_t const offset = block ? (sz_size_t)pointer - (sz_size_t)block->host : 0;
    if (block && offset <= block->bytes && bytes <= block->bytes - offset) {
        // The command buffer retains the resource before the registry lock is released.
        ((void (*)(void *, SEL, void *, sz_size_t))objc_msgSend)(call->encoder, sel_registerName("useResource:usage:"),
                                                                 block->buffer, 3);
        bound->buffer = block->buffer, bound->offset = offset, found = sz_true_k;
    }
    os_unfair_lock_unlock(&state->lock);
    return found;
}

/** Allocates a shared buffer on the device of @p stream, or on the system default device for a null
 *  one, as every Metal block is host-visible. */
STRINGZILLA_INLINE void *sz_allocate_unified_metal_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    sz_unused_(handle);
    void *const created = record ? STRINGZILLA_NULL : MTLCreateSystemDefaultDevice();
    sz_device_metal_t_ *const state = record ? record->state
                                             : (created ? sz_device_state_metal_(created) : STRINGZILLA_NULL);
    // A buffer holds at least one byte, so an empty request still gets a block to free.
    bytes = bytes ? bytes : 1;
    void *const buffer = state ? ((void *(*)(void *, SEL, sz_size_t, sz_size_t))objc_msgSend)(
                                     state->device, sel_registerName("newBufferWithLength:options:"), bytes,
                                     (sz_size_t)sz_metal_storage_shared_k)
                               : STRINGZILLA_NULL;
    // The buffer keeps its device alive, and with it the state, so the created reference goes.
    if (created) sz_metal_do_(created, "release");
    if (!buffer) return STRINGZILLA_NULL;
    char *const host = (char *)sz_metal_get_(buffer, "contents");

    sz_bool_t registered = sz_true_k;
    os_unfair_lock_lock(&state->lock);
    sz_metal_block_t *const grown = (sz_metal_block_t *)sz_metal_reserve_(
        state->blocks, state->blocks_count, &state->blocks_capacity, sizeof(sz_metal_block_t));
    if (grown) state->blocks = grown;
    else registered = sz_false_k;
    if (registered) {
        sz_size_t const position = sz_metal_blocks_upto_(state, host);
        memmove(state->blocks + position + 1, state->blocks + position,
                (state->blocks_count - position) * sizeof(sz_metal_block_t));
        sz_metal_block_t *const block = state->blocks + position;
        block->buffer = buffer, block->host = host, block->bytes = bytes;
        ++state->blocks_count;
    }
    os_unfair_lock_unlock(&state->lock);
    if (!registered) sz_metal_do_(buffer, "release");
    return registered ? host : STRINGZILLA_NULL;
}

/** Unregisters and releases the block starting at @p pointer if @p state holds it. */
STRINGZILLA_INLINE sz_bool_t sz_metal_free_in_(sz_device_metal_t_ *state, void *pointer) {
    void *released = STRINGZILLA_NULL;
    os_unfair_lock_lock(&state->lock);
    sz_size_t const upto = sz_metal_blocks_upto_(state, (char const *)pointer);
    sz_metal_block_t *const block = upto ? state->blocks + upto - 1 : STRINGZILLA_NULL;
    if (block && block->host == pointer) {
        released = block->buffer;
        memmove(block, block + 1, (state->blocks_count - upto) * sizeof(sz_metal_block_t));
        --state->blocks_count;
    }
    os_unfair_lock_unlock(&state->lock);
    if (released) sz_metal_do_(released, "release");
    return (sz_bool_t)(released != STRINGZILLA_NULL);
}

/** Frees a block through any stream or a null one, searching the device of @p stream first and then
 *  every listed device, so a block outlives the stream that allocated it. */
STRINGZILLA_INLINE void sz_free_unified_metal_(void *pointer, sz_size_t bytes, void *handle, sz_stream_t stream) {
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    sz_unused_(bytes && handle);
    if (!pointer || (record && sz_metal_free_in_(record->state, pointer))) return;
    sz_size_t const devices = sz_metal_list_devices_();
    for (sz_size_t ordinal = 0; ordinal != devices; ++ordinal) {
        void *const device = sz_metal_device_(ordinal);
        if (!device) continue;
        objc_sync_enter((id)device);
        sz_device_metal_t_ *const state = sz_device_find_metal_(device);
        objc_sync_exit((id)device);
        sz_bool_t const freed = state ? sz_metal_free_in_(state, pointer) : sz_false_k;
        sz_metal_do_(device, "release");
        if (freed) return;
    }
}

/**
 *  @brief Waits for every command buffer committed on the queue of @p stream so far, the ones an
 *      adopted queue's owner committed included, then drops the tracked ones once no other join
 *      still reads their statuses.
 *  @return @c sz_success_k, or @c sz_device_code_mismatch_k if the marker or tracked work failed.
 */
STRINGZILLA_INLINE sz_status_t sz_stream_synchronize_metal_(sz_stream_t stream) {
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    if (!record) return sz_missing_gpu_k;
    // A queue completes command buffers in commit order, so an empty one committed last drains it.
    void *const pool = objc_autoreleasePoolPush();
    void *const marker = sz_metal_get_(record->queue, "commandBuffer");
    os_unfair_lock_lock(&record->commands_lock);
    sz_size_t const count = record->commands_count;
    sz_status_t status = record->commands_status;
    ++record->commands_waiters;
    if (marker) sz_metal_do_(marker, "commit");
    os_unfair_lock_unlock(&record->commands_lock);

    if (marker) sz_metal_do_(marker, "waitUntilCompleted");
    if (!marker || sz_metal_count_(marker, "status") != sz_metal_commands_completed_k) {
        // Without a completed marker only the tracked buffers can still be waited for.
        status = sz_device_code_mismatch_k;
        for (sz_size_t index = 0; index != count; ++index) {
            os_unfair_lock_lock(&record->commands_lock);
            void *const commands = record->commands[index];
            os_unfair_lock_unlock(&record->commands_lock);
            sz_metal_do_(commands, "waitUntilCompleted");
        }
    }
    objc_autoreleasePoolPop(pool);

    // Keep the statuses until every join that took a snapshot has read them.
    os_unfair_lock_lock(&record->commands_lock);
    for (sz_size_t index = 0; index != count; ++index)
        if (sz_metal_count_(record->commands[index], "status") != sz_metal_commands_completed_k)
            status = sz_device_code_mismatch_k;
    record->commands_drained = sz_max_of_two(record->commands_drained, count);
    --record->commands_waiters;
    if (!record->commands_waiters) record->commands_status = sz_success_k;
    if (!record->commands_waiters && record->commands_drained) {
        sz_size_t const drained = record->commands_drained;
        for (sz_size_t index = 0; index != drained; ++index) sz_metal_do_(record->commands[index], "release");
        record->commands_count -= drained;
        memmove(record->commands, record->commands + drained, record->commands_count * sizeof(void *));
        record->commands_drained = 0;
    }
    os_unfair_lock_unlock(&record->commands_lock);
    return status;
}

/** Waits for queued tape writes before taking a command-buffer slot for the reader. */
STRINGZILLA_INLINE sz_status_t sz_device_enter_tape_metal_(sz_stream_t stream, sz_size_t strings_count,
                                                           sz_metal_call_t *call) {
    if (strings_count) {
        sz_status_t const status = sz_stream_synchronize_metal_(stream);
        if (status != sz_success_k) {
            call->record = STRINGZILLA_NULL, call->commands = STRINGZILLA_NULL, call->encoder = STRINGZILLA_NULL;
            return status;
        }
    }
    return sz_device_enter_metal_(stream, call);
}

/** Moves a block once @p stream drains, so no queued kernel still writes the old one; a null stream
 *  has nothing queued and copies at once. */
STRINGZILLA_INLINE void *sz_reallocate_unified_metal_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                      void *handle, sz_stream_t stream) {
    if (!new_bytes) {
        sz_free_unified_metal_(pointer, old_bytes, handle, stream);
        return STRINGZILLA_NULL;
    }
    void *const moved = sz_allocate_unified_metal_(new_bytes, handle, stream);
    if (!moved || !pointer) return moved;
    if (stream && sz_stream_synchronize_metal_(stream) != sz_success_k) {
        sz_free_unified_metal_(moved, new_bytes, handle, stream);
        return STRINGZILLA_NULL;
    }
    memcpy(moved, pointer, sz_min_of_two(old_bytes, new_bytes));
    sz_free_unified_metal_(pointer, old_bytes, handle, stream);
    return moved;
}

STRINGZILLA_INLINE sz_status_t sz_allocator_init_unified_metal_(sz_allocator_t *allocator) {
    allocator->allocate = sz_allocate_unified_metal_;
    allocator->reallocate = sz_reallocate_unified_metal_;
    allocator->free = sz_free_unified_metal_;
    allocator->handle = STRINGZILLA_NULL;
    return sz_success_k;
}

/** Allocates a shared buffer on the device of @p stream, refusing a null one, as device blocks on
 *  CUDA and ROCm need their stream. */
STRINGZILLA_INLINE void *sz_allocate_device_metal_(sz_size_t bytes, void *handle, sz_stream_t stream) {
    return stream ? sz_allocate_unified_metal_(bytes, handle, stream) : STRINGZILLA_NULL;
}

/** Moves a block as @ref sz_reallocate_unified_metal_ does; without a stream it only frees. */
STRINGZILLA_INLINE void *sz_reallocate_device_metal_(void *pointer, sz_size_t old_bytes, sz_size_t new_bytes,
                                                     void *handle, sz_stream_t stream) {
    return stream || !new_bytes ? sz_reallocate_unified_metal_(pointer, old_bytes, new_bytes, handle, stream)
                                : STRINGZILLA_NULL;
}

/** Kernel @p name's pipeline from the library built out of @p source, built on first use under the
 *  lock. @return The pipeline, or null when it fails to build. */
STRINGZILLA_INLINE void *sz_metal_pipeline_(sz_stream_metal_t_ *record, char const *source, char const *name) {
    sz_device_metal_t_ *const state = record->state;
    // Metal 4.0, which every Apple GPU runs from macOS 26, with no unsafe floating-point
    // optimizations and precise library functions: kernels name `fast::` where speed wins
    sz_size_t const language_version = (4u << 16) | 0u;
    sz_ssize_t const math_mode_safe = 0, math_functions_precise = 1;
    void *pipeline = STRINGZILLA_NULL;
    os_unfair_lock_lock(&state->lock);
    sz_size_t source_length = 0, name_length = 0;
    while (name[name_length]) ++name_length;
    sz_size_t slot = 0;
    for (; slot != state->libraries_count; ++slot) {
        char const *const cached_source = state->libraries[slot].source;
        if (cached_source == source) break;
        // Sources run to hundreds of kilobytes, and grid sizing looks pipelines up per dispatch.
        if (!source_length)
            while (source[source_length]) ++source_length;
        sz_size_t cached_length = 0;
        while (cached_source[cached_length]) ++cached_length;
        if (cached_length == source_length && sz_equal_serial_(cached_source, source, source_length)) break;
    }
    void *const cached_library = slot < state->libraries_count ? state->libraries[slot].library : STRINGZILLA_NULL;
    for (sz_size_t index = 0; index != state->pipelines_count; ++index) {
        sz_metal_pipeline_t const *const entry = state->pipelines + index;
        if (entry->library != cached_library) continue;
        sz_size_t cached_length = 0;
        while (entry->name[cached_length]) ++cached_length;
        if (cached_length == name_length && sz_equal_serial_(entry->name, name, name_length)) {
            pipeline = entry->pipeline;
            break;
        }
    }
    if (pipeline) {
        os_unfair_lock_unlock(&state->lock);
        return pipeline;
    }
    sz_metal_pipeline_t *const pipelines = (sz_metal_pipeline_t *)sz_metal_reserve_(
        state->pipelines, state->pipelines_count, &state->pipelines_capacity, sizeof(sz_metal_pipeline_t));
    if (!pipelines) {
        os_unfair_lock_unlock(&state->lock);
        return STRINGZILLA_NULL;
    }
    state->pipelines = pipelines;
    void *const pool = objc_autoreleasePoolPush();
    if (slot == state->libraries_count) {
        sz_metal_library_t *const libraries = (sz_metal_library_t *)sz_metal_reserve_(
            state->libraries, state->libraries_count, &state->libraries_capacity, sizeof(sz_metal_library_t));
        if (libraries) {
            state->libraries = libraries;
            void *const options = sz_metal_get_(sz_metal_get_((void *)objc_getClass("MTLCompileOptions"), "alloc"),
                                                "init");
            ((void (*)(void *, SEL, sz_size_t))objc_msgSend)(options, sel_registerName("setLanguageVersion:"),
                                                             language_version);
            ((void (*)(void *, SEL, sz_ssize_t))objc_msgSend)(options, sel_registerName("setMathMode:"),
                                                              math_mode_safe);
            ((void (*)(void *, SEL, sz_ssize_t))objc_msgSend)(
                options, sel_registerName("setMathFloatingPointFunctions:"), math_functions_precise);
            void *error = STRINGZILLA_NULL;
            void *const library = ((void *(*)(void *, SEL, void *, void *, void **))objc_msgSend)(
                state->device, sel_registerName("newLibraryWithSource:options:error:"),
                ((void *(*)(void *, SEL, void *))objc_msgSend)(sz_metal_string_(sz_metal_prelude_source),
                                                               sel_registerName("stringByAppendingString:"),
                                                               sz_metal_string_(source)),
                options, &error);
            sz_metal_do_(options, "release");
            if (library) {
                libraries[slot].source = source;
                libraries[slot].library = library;
                ++state->libraries_count;
            }
        }
    }
    if (slot < state->libraries_count) {
        void *const function = ((void *(*)(void *, SEL, void *))objc_msgSend)(
            state->libraries[slot].library, sel_registerName("newFunctionWithName:"), sz_metal_string_(name));
        void *error = STRINGZILLA_NULL;
        if (function) {
            pipeline = ((void *(*)(void *, SEL, void *, void **))objc_msgSend)(
                state->device, sel_registerName("newComputePipelineStateWithFunction:error:"), function, &error);
            sz_metal_do_(function, "release");
        }
    }
    objc_autoreleasePoolPop(pool);
    if (pipeline) {
        sz_metal_pipeline_t *const entry = state->pipelines + state->pipelines_count++;
        entry->name = name, entry->library = state->libraries[slot].library, entry->pipeline = pipeline;
    }
    os_unfair_lock_unlock(&state->lock);
    return pipeline;
}

/** Threads a GPU core keeps live, as CUDA's maxThreadsPerMultiProcessor: live threadgroups times
 *  their threads, counted on an Apple10 M5 Pro and taken to hold on Apple7 through Apple9. */
enum { sz_threads_per_core_metal_k = 2048 };

/** Threadgroups of @p threads that stay resident across the device of @p call: its cores times the
 *  groups of @p threads a core keeps live, as CUDA's multiprocessors times blocks per SM. */
STRINGZILLA_INLINE sz_size_t sz_resident_groups_metal_(sz_metal_call_t const *call, sz_size_t threads) {
    sz_size_t const per_core = sz_threads_per_core_metal_k / threads;
    return call->record->state->cores * sz_max_of_two(per_core, (sz_size_t)1);
}

/** Gives each threadgroup @p encoder dispatches next @p bytes of threadgroup memory at @p index. */
STRINGZILLA_INLINE void sz_metal_threadgroup_memory_(void *encoder, sz_size_t bytes, sz_size_t index) {
    ((void (*)(void *, SEL, sz_size_t, sz_size_t))objc_msgSend)(
        encoder, sel_registerName("setThreadgroupMemoryLength:atIndex:"), bytes, index);
}

/**
 *  @brief Binds @p buffers from index zero and @p arguments right after them, then encodes
 *      @p pipeline over @p groups threadgroups of @p threads, leaving the call open.
 *
 *  A compute encoder runs its dispatches serially, each seeing the writes of those before it, so a
 *  multi-pass call encodes every pass here and pays for one command buffer. An unbound entry of
 *  @p buffers binds nothing, for a kernel that never reads it.
 */
STRINGZILLA_INLINE void sz_metal_enqueue_(void *encoder, void *pipeline, sz_metal_bound_t const *buffers,
                                          sz_size_t buffers_count, void const *arguments, sz_size_t arguments_bytes,
                                          sz_metal_size_t groups, sz_metal_size_t threads) {
    for (sz_size_t index = 0; index != buffers_count; ++index)
        ((void (*)(void *, SEL, void *, sz_size_t, sz_size_t))objc_msgSend)(
            encoder, sel_registerName("setBuffer:offset:atIndex:"), buffers[index].buffer, buffers[index].offset,
            index);
    if (arguments_bytes)
        ((void (*)(void *, SEL, void const *, sz_size_t, sz_size_t))objc_msgSend)(
            encoder, sel_registerName("setBytes:length:atIndex:"), arguments, arguments_bytes, buffers_count);
    ((void (*)(void *, SEL, void *))objc_msgSend)(encoder, sel_registerName("setComputePipelineState:"), pipeline);
    ((void (*)(void *, SEL, sz_metal_size_t, sz_metal_size_t))objc_msgSend)(
        encoder, sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
}

/**
 *  @brief Encodes kernel @p name of @p source into @p call, as @ref sz_metal_enqueue_ does.
 *  @return @c sz_success_k, or @c sz_device_code_mismatch_k for a kernel or encoder that fails.
 */
STRINGZILLA_INLINE sz_status_t sz_metal_encode_(sz_metal_call_t *call, char const *source, char const *name,
                                                sz_metal_bound_t const *buffers, sz_size_t buffers_count,
                                                void const *arguments, sz_size_t arguments_bytes,
                                                sz_metal_size_t groups, sz_metal_size_t threads) {
    void *const pipeline = sz_metal_pipeline_(call->record, source, name);
    void *const encoder = pipeline ? call->encoder : STRINGZILLA_NULL;
    if (!encoder) return sz_device_code_mismatch_k;
    sz_metal_enqueue_(encoder, pipeline, buffers, buffers_count, arguments, arguments_bytes, groups, threads);
    return sz_success_k;
}

/**
 *  @brief Closes @p call: commits what it encoded when @p status is a success, so it starts running
 *      while the host moves on, and drops it otherwise.
 *  @return @p status, or @c sz_bad_alloc_k when the commit cannot be tracked for a synchronization.
 */
STRINGZILLA_INLINE sz_status_t sz_metal_commit_(sz_metal_call_t *call, sz_status_t status) {
    if (call->encoder) sz_metal_do_(call->encoder, "endEncoding"), sz_metal_do_(call->encoder, "release");
    if (call->commands) {
        sz_stream_metal_t_ *const record = call->record;
        sz_bool_t tracked = sz_false_k;
        os_unfair_lock_lock(&record->commands_lock);
        // A join's snapshot still names the completed prefix until its last reader leaves.
        sz_size_t const reclaimable = !record->commands_waiters && record->commands_count == record->commands_capacity
                                          ? record->commands_count
                                          : 0;
        sz_size_t finished = 0;
        for (; finished != reclaimable; ++finished) {
            sz_size_t const state = sz_metal_count_(record->commands[finished], "status");
            if (state < sz_metal_commands_completed_k) break;
            if (state != sz_metal_commands_completed_k) record->commands_status = sz_device_code_mismatch_k;
            sz_metal_do_(record->commands[finished], "release");
        }
        record->commands_count -= finished;
        if (finished && record->commands_count)
            memmove(record->commands, record->commands + finished, record->commands_count * sizeof(void *));
        void **const grown = status == sz_success_k
                                 ? (void **)sz_metal_reserve_(record->commands, record->commands_count,
                                                              &record->commands_capacity, sizeof(void *))
                                 : STRINGZILLA_NULL;
        if (grown) {
            record->commands = grown;
            sz_metal_do_(call->commands, "commit");
            record->commands[record->commands_count++] = call->commands;
            tracked = sz_true_k;
        }
        os_unfair_lock_unlock(&record->commands_lock);
        if (!tracked) sz_metal_do_(call->commands, "release");
        if (!tracked && status == sz_success_k) status = sz_bad_alloc_k;
    }
    call->commands = STRINGZILLA_NULL, call->encoder = STRINGZILLA_NULL;
    return status;
}

/**
 *  @brief Binds the payload of the tape @p strings into @p data and its offsets into @p offsets,
 *      for a kernel reading it through @c sz_strings_tape_metal_t , as Metal has no device
 *      function pointers to call an accessor through. Earlier tape writes must have completed.
 *  @return @c sz_success_k, or @c sz_device_memory_mismatch_k for an accessor, unregistered
 *      memory or a payload shorter than its tape.
 */
STRINGZILLA_INLINE sz_status_t sz_metal_tape_call_(sz_metal_call_t *call, sz_strings_view_t const *strings,
                                                   sz_metal_bound_t *data, sz_metal_bound_t *offsets) {
    sz_bool_t const wide = (sz_bool_t)(strings->layout == sz_strings_u64_tape_k);
    sz_size_t const offset_bytes = wide ? sizeof(sz_u64_t) : sizeof(sz_u32_t);
    void const *const offsets_block = wide ? (void const *)strings->data.u64_tape.offsets
                                           : (void const *)strings->data.u32_tape.offsets;
    if (strings->layout == sz_strings_accessor_k || strings->count >= STRINGZILLA_SIZE_MAX / offset_bytes)
        return sz_device_memory_mismatch_k;
    if (!sz_metal_resolve_call_(call, offsets_block, (strings->count + 1) * offset_bytes, offsets))
        return sz_device_memory_mismatch_k;
    sz_size_t const end = sz_strings_view_offset_(strings, strings->count);
    sz_cptr_t const payload = sz_strings_view_data_(strings);
    data->buffer = STRINGZILLA_NULL, data->offset = 0;
    if (!payload) return end ? sz_device_memory_mismatch_k : sz_success_k;
    return sz_metal_resolve_call_(call, payload, end, data) ? sz_success_k : sz_device_memory_mismatch_k;
}

#pragma endregion Context

#pragma region Producers

/** The capabilities Metal device @p ordinal runs, in the order the system lists them. The baseline
 *  needs Apple7, whose threadgroup atomics and simdgroup scans the kernels use. */
STRINGZILLA_INLINE sz_status_t sz_capabilities_detected_metal_(sz_size_t ordinal, sz_capability_t *capabilities) {
    *capabilities = 0;
    if (ordinal >= sz_metal_list_devices_()) return sz_missing_gpu_k;
    void *const metal_device = sz_metal_device_(ordinal);
    if (!metal_device) return sz_device_code_mismatch_k;
    SEL const supports = sel_registerName("supportsFamily:");
    if (((signed char (*)(void *, SEL, sz_size_t))objc_msgSend)(metal_device, supports,
                                                                (sz_size_t)sz_metal_family_apple7_k))
        *capabilities = sz_cap_metal_k;
    sz_metal_do_(metal_device, "release");
    return sz_success_k;
}

/** Fills a record retaining @p queue, on the state of its device. */
STRINGZILLA_INLINE sz_status_t sz_stream_fill_metal_(void *queue, sz_stream_t *stream) {
    sz_device_metal_t_ *const state = sz_device_state_metal_(sz_metal_get_(queue, "device"));
    if (!state) return sz_bad_alloc_k;
    sz_stream_metal_t_ *const record = (sz_stream_metal_t_ *)calloc(1, sizeof(sz_stream_metal_t_));
    if (!record) return sz_bad_alloc_k;
    // Zero is `OS_UNFAIR_LOCK_INIT`, so the cleared record starts unlocked.
    record->state = state;
    // A default queue holds 64 uncompleted command buffers, so a commit sheds before it grows.
    record->commands = (void **)malloc(64 * sizeof(void *)), record->commands_capacity = 64;
    if (!record->commands) {
        free(record);
        return sz_bad_alloc_k;
    }
    record->queue = sz_metal_get_(queue, "retain");
    *stream = (sz_stream_t)record;
    return sz_success_k;
}

/** Opens a command queue in a record on Metal device @p ordinal, in the system's listing order. */
STRINGZILLA_INLINE sz_status_t sz_stream_init_metal_(sz_size_t ordinal, sz_stream_t *stream) {
    *stream = STRINGZILLA_NULL;
    if (ordinal >= sz_metal_list_devices_()) return sz_missing_gpu_k;
    void *const metal_device = sz_metal_device_(ordinal);
    if (!metal_device) return sz_device_code_mismatch_k;
    void *const queue = sz_metal_get_(metal_device, "newCommandQueue");
    sz_metal_do_(metal_device, "release");
    if (!queue) return sz_bad_alloc_k;
    sz_status_t const status = sz_stream_fill_metal_(queue, stream);
    sz_metal_do_(queue, "release");
    return status;
}

/** Wraps @p vendor_stream, a caller-kept @c id<MTLCommandQueue> of Metal device @p ordinal, in a
 *  record, null for a queue of the library's own there, as Metal has no default one. */
STRINGZILLA_INLINE sz_status_t sz_stream_adopt_metal_(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    *stream = STRINGZILLA_NULL;
    if (!vendor_stream) return sz_stream_init_metal_(ordinal, stream);
    if (ordinal >= sz_metal_list_devices_()) return sz_missing_gpu_k;
    void *const metal_device = sz_metal_device_(ordinal);
    sz_bool_t const reachable = (sz_bool_t)(sz_metal_get_(vendor_stream, "device") == metal_device);
    sz_metal_do_(metal_device, "release");
    return reachable ? sz_stream_fill_metal_(vendor_stream, stream) : sz_device_memory_mismatch_k;
}

/** Waits for the command buffers of the record @p stream, then releases its queue and the record;
 *  the device's blocks and pipelines stay for its other streams. */
STRINGZILLA_INLINE void sz_stream_free_metal_(sz_stream_t stream) {
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    if (!record) return;
    sz_unused_(sz_stream_synchronize_metal_(stream));
    for (sz_size_t index = 0; index != record->commands_count; ++index)
        sz_metal_do_(record->commands[index], "release");
    free(record->commands);
    sz_metal_do_(record->queue, "release");
    free(record);
}

/** Queues a blit of @p bytes between two blocks this library's allocators made on the device of
 *  @p stream, which stay alive and unchanged until the stream is joined; any other memory has no
 *  buffer to blit, so the copy waits for the stream first, as CUDA's pageable copies do. */
STRINGZILLA_INLINE sz_status_t sz_memory_copy_metal_(void *target, void const *source, sz_size_t bytes,
                                                     sz_stream_t stream) {
    sz_metal_call_t call;
    sz_metal_bound_t from, to;
    call.record = sz_stream_record_metal_(stream), call.commands = STRINGZILLA_NULL, call.encoder = STRINGZILLA_NULL;
    if (!call.record) return sz_missing_gpu_k;
    if (!bytes) return sz_success_k;
    sz_bool_t const source_found = sz_metal_resolve_(call.record, source, bytes, &from);
    sz_bool_t const target_found = sz_metal_resolve_(call.record, target, bytes, &to);
    // A range starting inside a registered block but running past it is no pageable memory.
    if ((!source_found && sz_metal_resolve_(call.record, source, 1, &from)) ||
        (!target_found && sz_metal_resolve_(call.record, target, 1, &to)))
        return sz_device_memory_mismatch_k;
    if (!source_found || !target_found) {
        sz_status_t const drained = sz_stream_synchronize_metal_(stream);
        if (drained == sz_success_k) memcpy(target, source, bytes);
        return drained;
    }
    void *const pool = objc_autoreleasePoolPush();
    call.commands = sz_metal_get_(sz_metal_get_(call.record->queue, "commandBuffer"), "retain");
    if (call.commands) call.encoder = sz_metal_get_(sz_metal_get_(call.commands, "blitCommandEncoder"), "retain");
    if (call.encoder)
        ((void (*)(void *, SEL, void *, sz_size_t, void *, sz_size_t, sz_size_t))objc_msgSend)(
            call.encoder, sel_registerName("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"), from.buffer,
            from.offset, to.buffer, to.offset, bytes);
    objc_autoreleasePoolPop(pool);
    return sz_metal_commit_(&call, call.encoder ? sz_success_k : sz_device_code_mismatch_k);
}

#if STRINGZILLA_HEADER_ONLY
STRINGZILLA_API sz_status_t sz_stream_init_metal(sz_size_t ordinal, sz_stream_t *stream) {
    return sz_stream_init_metal_(ordinal, stream);
}
STRINGZILLA_API sz_status_t sz_stream_adopt_metal(sz_size_t ordinal, void *vendor_stream, sz_stream_t *stream) {
    return sz_stream_adopt_metal_(ordinal, vendor_stream, stream);
}
STRINGZILLA_API void sz_stream_free_metal(sz_stream_t stream) { sz_stream_free_metal_(stream); }
STRINGZILLA_API sz_status_t sz_stream_synchronize_metal(sz_stream_t stream) {
    return sz_stream_synchronize_metal_(stream);
}
#endif

#pragma endregion Producers

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_METAL_H_
