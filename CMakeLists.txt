# StringZilla CMakeLists.txt
#
# This file defines several library build & installation targets:
#
# * stringzilla_abi: The C headers of `c/`, declaring the public interface, with nothing to link.
# * stringzilla_types: The containers of `include/stringzilla/*.hpp`, calling nothing the library exports.
# * stringzilla_cpp: The C++ SDK of `cpp/`, over `stringzilla_types` and `stringzilla_static`.
# * stringzilla_header: A header-only library with the C headers, the containers and the kernels they inline.
# * stringzilla_static: A static library with dynamic SIMD dispatch, and the GPU backends STRINGZILLA_CUDA_ARCH,
#   STRINGZILLA_ROCM_ARCH and STRINGZILLA_METAL_ARCH ask for, side by side.
# * stringzilla_shared: The same as a shared library, on every platform but WebAssembly. Both are always declared, and
#   STRINGZILLA_BUILD_LIBRARIES builds them by default and installs them.
# * stringzilla_python: The CPython extension over `stringzilla_static`, with STRINGZILLA_BUILD_PYTHON.
# * stringzilla_node: The Node addon over `stringzilla_static`, with STRINGZILLA_BUILD_NODE, which cmake-js sets.
# * stringzilla_wasm: The JavaScript module over `stringzilla_static`, under Emscripten.
# * stringzilla_swift: `stringzilla_static` packaged for SwiftPM, with STRINGZILLA_BUILD_SWIFT.
#
# Consumers link the same namespaced spellings whether pulled in with `add_subdirectory` or found with `find_package`:
#
# * stringzilla::abi, stringzilla::types, stringzilla::cpp, stringzilla::header, stringzilla::static,
#   stringzilla::shared.
#
# Tests:
#
# * stringzilla_test: The dispatch points, the C++ interface, and every kernel the static library defines.
# * stringzilla_shared_test: The dispatch points and GPU kernels, through the shared library.
# * stringzilla_parallel_test: The tile scheduler and batch verbs of the Python and Node packages.
# * stringzilla_cpu_header_test: The kernels compiled inline, header-only, and the dispatch-point stubs.
# * stringzilla_cuda_header_test, stringzilla_rocm_header_test: Header-only normalization on a stream another unit made.
#
# Benchmarks:
#
# * stringzilla_bench: The dispatch points against the standard baselines, and every kernel the static library
#   defines against its serial twin.
# * stringzilla_cpu_header_bench: The public capability kernels compiled inline, header-only.
#
# Python, Node, and Swift build their artifacts through this file, while Rust's `build.rs` and Go's cgo link
# `stringzilla_static`; Java and C# load `stringzilla_shared`.
cmake_minimum_required(VERSION 4.3)

# Every binding reads its version from `VERSION`, which the release bumps.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" stringzilla_version_line_ LIMIT_COUNT 1)
# CMake versions are numeric, so the pre-release suffix of `VERSION` stays out of `PROJECT_VERSION`.
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" stringzilla_version_ "${stringzilla_version_line_}")
project(
    stringzilla
    VERSION ${stringzilla_version_}
    LANGUAGES C CXX
    DESCRIPTION "Search, hash, sort, and fuzzy-match strings faster via SWAR, SIMD, and GPGPU"
    HOMEPAGE_URL "https://github.com/ashvardanian/StringZilla"
)

# The floors are the newest GCC and Clang an Ubuntu LTS packages; the Android NDK pins a Clang of its own.
foreach (language_ C CXX)
    set(compiler_ "${CMAKE_${language_}_COMPILER_ID}")
    set(version_ "${CMAKE_${language_}_COMPILER_VERSION}")
    if (compiler_ STREQUAL "GNU" AND version_ VERSION_LESS 15)
        message(FATAL_ERROR "${language_} needs GCC 15 or newer, not ${version_}")
    elseif (
        compiler_ STREQUAL "Clang"
        AND NOT ANDROID
        AND version_ VERSION_LESS 22
    )
        message(FATAL_ERROR "${language_} needs Clang 22 or newer, not ${version_}")
    elseif (compiler_ STREQUAL "MSVC" AND MSVC_VERSION VERSION_LESS 1950)
        message(FATAL_ERROR "${language_} needs Visual Studio 2026 or newer, not MSVC ${version_}")
    endif ()
endforeach ()

# Standards are floors each target declares, so a parent project's units and the fetched dependencies build at the
# standard they pick for themselves.
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_EXTENSIONS OFF)
# No target uses C++20 modules, and a Clang installed without `clang-scan-deps` would fail every C++ unit.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

message(STATUS "C Compiler ID: ${CMAKE_C_COMPILER_ID}")
message(STATUS "C Compiler Version: ${CMAKE_C_COMPILER_VERSION}")
message(STATUS "C Compiler: ${CMAKE_C_COMPILER}")
message(STATUS "C++ Compiler ID: ${CMAKE_CXX_COMPILER_ID}")
message(STATUS "C++ Compiler Version: ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")

if (CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(STATUS "Pointer size: 64-bit")
else ()
    message(STATUS "Pointer size: 32-bit")
endif ()

# Set a default build type to "Release" if none was specified - as a plain directory-scope variable,
# so a subproject build never forces its default into the parent project's cache.
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Setting build type to 'Release' as none was specified.")
    set(CMAKE_BUILD_TYPE Release)
endif ()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# Enable the in-repo Git hooks. Git will not auto-run hooks shipped inside a clone (that would let any cloned repo
# execute code), so point `core.hooksPath` at `.githooks` here - configuring the build arms the `pre-commit` checks.
# Skipped when built as a subproject or without `.git` (tarball / export builds).
if (PROJECT_IS_TOP_LEVEL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    execute_process(
        COMMAND git config core.hooksPath .githooks
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE stringzilla_hooks_status_
        OUTPUT_QUIET ERROR_QUIET
    )
    # `git clang-format` skips `.hip` and `.metal` unless told, while `pre-commit` judges them.
    execute_process(
        COMMAND git config clangFormat.extensions c,h,cc,cpp,hpp,cu,cuh,hip,metal
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_QUIET ERROR_QUIET
    )
    if (stringzilla_hooks_status_ EQUAL 0)
        message(STATUS "stringzilla: Git hooks enabled (core.hooksPath -> .githooks)")
    endif ()
endif ()

# Every binding's build runs this file as the top-level project, so the tests, the benchmarks and the GPUs stay off
# unless asked for, as the presets do: none of them fetches {fmt} or sprouts CUDA just because `nvcc` is on the PATH.
option(STRINGZILLA_INSTALL "Install CMake targets" ${PROJECT_IS_TOP_LEVEL})
option(STRINGZILLA_BUILD_TEST "Compile a native unit test in C++" OFF)
option(STRINGZILLA_BUILD_BENCH "Compile a native benchmark in C++" OFF)
option(STRINGZILLA_BUILD_LIBRARIES
       "Compile stringzilla_static and stringzilla_shared in the default build and install them"
       ${PROJECT_IS_TOP_LEVEL}
)
option(STRINGZILLA_BUILD_PYTHON "Compile the CPython extension over the static library" OFF)
option(STRINGZILLA_BUILD_NODE "Compile the Node addon over the static library; cmake-js switches it on" OFF)
option(STRINGZILLA_BUILD_SWIFT "Package the static library for SwiftPM, as an XCFramework or an artifact bundle" OFF)
set(STRINGZILLA_CUDA_ARCH
    ""
    CACHE STRING "NVIDIA code the libraries, tests and benchmarks build for: all, native or one"
)
set(STRINGZILLA_ROCM_ARCH
    ""
    CACHE STRING "AMD target the libraries, tests and benchmarks build for: all, native or one"
)
set(STRINGZILLA_METAL_ARCH
    ""
    CACHE STRING "Apple GPU family the Metal unit serves: all or one"
)
option(STRINGZILLA_WERROR "Treat compiler warnings as errors" OFF)
set(STRINGZILLA_BUILD_SANITIZERS
    "off"
    CACHE STRING "Sanitizers for StringZilla's tests, benchmarks and archives: off, address with undefined, or thread"
)
set_property(CACHE STRINGZILLA_BUILD_SANITIZERS PROPERTY STRINGS off address thread)
if (NOT STRINGZILLA_BUILD_SANITIZERS MATCHES "^(off|address|thread)$")
    message(FATAL_ERROR "STRINGZILLA_BUILD_SANITIZERS is off, address or thread, not '${STRINGZILLA_BUILD_SANITIZERS}'")
endif ()

# Clang source-based coverage for the header-only library. Recipe (single-arch, native backends only): cmake -B
# build_cov -DSTRINGZILLA_BUILD_COVERAGE=1 -DCMAKE_CXX_COMPILER=clang++ cmake --build
# build_cov --target stringzilla_test -j LLVM_PROFILE_FILE=/tmp/sz.profraw ./build_cov/stringzilla_test
# llvm-profdata merge -sparse /tmp/sz.profraw -o /tmp/sz.profdata llvm-cov report ./build_cov/stringzilla_test
# -instr-profile=/tmp/sz.profdata include/stringzilla/ `-march=native` compiles out the non-native backends, so a
# faithful picture needs `llvm-profdata merge` across per-ISA builds (native x86 + qemu-aarch64 for NEON/SVE + the RVV
# qemu toolchain).
option(STRINGZILLA_BUILD_COVERAGE "Instrument with Clang source-based coverage" OFF)
# Seeded from the environment at the first configure, so `cargo` and `cmake-js` honour `STRINGZILLA_MARCH=native`.
set(STRINGZILLA_MARCH
    "$ENV{STRINGZILLA_MARCH}"
    CACHE STRING "The `-march` floor, like x86-64-v3 or native, or a WebAssembly module's SIMD capability, like v128"
)
option(STRINGZILLA_MULTIVERSIONED
       "Keep every capability above the floor, or only the best one STRINGZILLA_MARCH implies" ON
)

# The kernel families the libraries compile, every one by default; a left-out family answers `sz_unsupported_k`.
include(cmake/stringzilla_features.cmake)
stringzilla_members_option(FAMILIES "${stringzilla_FAMILIES_members_}" "Kernel families to compile, such as find;hash")
foreach (family_ IN LISTS stringzilla_FAMILIES_left_out_)
    list(APPEND stringzilla_selection_definitions_ ${stringzilla_FAMILIES_${family_}_switch_}=0)
endforeach ()

include(cmake/stringzilla_platform.cmake)

# One compile probe per capability under `probes/`, defining `STRINGZILLA_TARGET_<CAPABILITY>` as the toolchain
# compiles it through `stringzilla::cpu_capabilities_compiled`, and as 0 through
# `stringzilla_cpu_capabilities_disabled_`. Below the options, as a native build also asks which ones this host runs.
include(cmake/stringzilla_probes.cmake)

include(cmake/stringzilla_gpu.cmake)

if (STRINGZILLA_MARCH)
    set(stringzilla_floor_ "${STRINGZILLA_MARCH}")
else ()
    set(stringzilla_floor_ "the portable floor")
endif ()
get_property(stringzilla_capabilities_compiled_ GLOBAL PROPERTY stringzilla_capabilities_compiled)
list(JOIN stringzilla_capabilities_compiled_ " " stringzilla_capabilities_summary_)
if (STRINGZILLA_MULTIVERSIONED)
    message(STATUS "StringZilla: multiversioned above ${stringzilla_floor_}")
else ()
    message(STATUS "StringZilla: monoversioned for ${stringzilla_floor_}: ${stringzilla_capabilities_summary_}")
endif ()

# Configuration
include(GNUInstallDirs)
set(stringzilla_include_build_dir_ "${PROJECT_SOURCE_DIR}/include/")

# CTest machinery only for top-level builds: a parent project decides its own testing story, and
# `add_test` calls below are inert without `enable_testing()`.
if (PROJECT_IS_TOP_LEVEL)
    include(CTest)
    enable_testing()
endif ()

if (MSVC)
    # Remove /RTC* from MSVC debug flags by default (it will be added back in the stringzilla_set_compiler_flags
    # function) Because /RTC* cannot be used without the crt so it needs to be disabled for that specific target
    string(REGEX REPLACE "/RTC[^ ]*" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
    string(REGEX REPLACE "/RTC[^ ]*" "" CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG}")
endif ()

include(cmake/stringzilla_compiler_flags.cmake)

# {fmt} formats the suites' assertion messages and reports. `FIND_PACKAGE_ARGS` lets a system copy satisfy it without
# touching the network, but only from the pinned version up, since older copies lack `fmt::println`.
if (STRINGZILLA_BUILD_TEST OR STRINGZILLA_BUILD_BENCH)
    include(FetchContent)
    FetchContent_Declare(
        fmt
        GIT_REPOSITORY https://github.com/fmtlib/fmt.git
        GIT_TAG 1be298e1bd68957e4cd352e1f676f00e07dcfb57 # 12.2.0
        FIND_PACKAGE_ARGS 12.2.0
    )
    FetchContent_MakeAvailable(fmt)
endif ()

# Native vendor sources remain separate objects so one C++ runner can link both CUDA and HIP. A vendor this build
# compiles takes its `capabilities_` target, and with it the vendor's flag.
function (stringzilla_add_gpu_suite target_ source_ enabled_ capabilities_)
    add_library(${target_} OBJECT ${source_})
    stringzilla_set_compiler_flags(${target_} 23)
    set_target_properties(
        ${target_} PROPERTIES CUDA_ARCHITECTURES "${stringzilla_cuda_resolved_architectures_}"
                              HIP_ARCHITECTURES "${stringzilla_rocm_resolved_architectures_}"
    )
    if (MSVC)
        target_compile_definitions(${target_} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>)
    endif ()
    # The cross suites include the C++ SDK's verbs from `cpp/`, as the CPU launchers do.
    target_link_libraries(${target_} PRIVATE stringzilla_cpu_capabilities_disabled_ stringzilla_cpp fmt::fmt)
    if (enabled_)
        target_link_libraries(${target_} PRIVATE ${capabilities_})
    endif ()
endfunction ()

# One CPU test or benchmark linking `library_`, whose capability `verdicts_` declare every kernel the
# toolchain builds (COMPILE), as the harnesses skip those this CPU lacks, or turn them all off, leaving
# the dispatch points (SERIAL).
function (stringzilla_add_cpu_launcher executable_ library_ verdicts_)
    add_executable(${executable_} ${ARGN})
    stringzilla_set_compiler_flags(${executable_} 23)
    if (verdicts_ STREQUAL "SERIAL")
        target_link_libraries(${executable_} PRIVATE stringzilla_cpu_capabilities_disabled_)
    else ()
        target_link_libraries(${executable_} PRIVATE stringzilla_cpu_capabilities_compiled)
    endif ()
    target_link_libraries(${executable_} PRIVATE ${library_} fmt::fmt)
endfunction ()

# Tests and benchmarks link the precompiled libraries below.

# Define our libraries, first the C interface and the header-only version.
#
# Published as `stringzilla::abi` and `stringzilla::header`: the namespace already says "stringzilla". The targets keep
# the long names, since a bare `header` would be a poor global one, and `EXPORT_NAME` advertises the short spellings to
# installed consumers.
add_library(stringzilla_abi INTERFACE)
set_target_properties(stringzilla_abi PROPERTIES EXPORT_NAME abi)
# MSVC reads BOM-less UTF-8 in the system code page, so consumers of these Unicode-commented headers need `/utf-8`.
target_compile_options(
    stringzilla_abi INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
)
target_include_directories(
    stringzilla_abi INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c>
                              $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# The containers, which need no define and link nothing beyond `stringzilla::abi`, as `cmake/stringzilla_types.cmake`
# checks. The roots are listed here, not only inherited from `stringzilla::abi`, as
# `$<TARGET_PROPERTY:...,INTERFACE_INCLUDE_DIRECTORIES>` does not follow links.
add_library(stringzilla_types INTERFACE)
set_target_properties(stringzilla_types PROPERTIES EXPORT_NAME types)
file(GLOB stringzilla_types_sources_ include/stringzilla/*.hpp include/stringzilla/small_string.h)
target_sources(stringzilla_types INTERFACE "$<BUILD_INTERFACE:${stringzilla_types_sources_}>")
target_include_directories(
    stringzilla_types
    INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c> $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
              $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(stringzilla_types INTERFACE stringzilla_abi)
target_compile_features(stringzilla_types INTERFACE cxx_std_23)

# The whole library header-only: the C headers and the kernels of `include/`, beside the containers. The C++ SDK of
# `cpp/` links the library, so it stays out. The roots are listed here, not only inherited, as
# `$<TARGET_PROPERTY:...,INTERFACE_INCLUDE_DIRECTORIES>` does not follow links.
add_library(stringzilla_header INTERFACE)
set_target_properties(stringzilla_header PROPERTIES EXPORT_NAME header)
target_include_directories(
    stringzilla_header
    INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c> $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
              $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(stringzilla_header INTERFACE stringzilla_abi)
# Consumers of the header target compile every kernel themselves, and link no dispatch points.
target_compile_definitions(stringzilla_header INTERFACE STRINGZILLA_HEADER_ONLY=1)
if (APPLE)
    set(stringzilla_embed_compiler_
        "$<AND:$<PLATFORM_ID:Darwin>,$<OR:$<COMPILE_LANG_AND_ID:C,Clang,AppleClang>,$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>>>"
    )
    if (IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(stringzilla_embed_install_dir_ "${CMAKE_INSTALL_INCLUDEDIR}")
    else ()
        set(stringzilla_embed_install_dir_ "$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}")
    endif ()
    set(stringzilla_embed_options_
        "$<${stringzilla_embed_compiler_}:$<BUILD_INTERFACE:--embed-dir=${stringzilla_include_build_dir_}>>"
        "$<${stringzilla_embed_compiler_}:$<INSTALL_INTERFACE:--embed-dir=${stringzilla_embed_install_dir_}>>"
    )
    target_compile_options(stringzilla_header INTERFACE ${stringzilla_embed_options_})
endif ()

include(cmake/stringzilla_types.cmake)

# The compiled core: `src/stringzilla.c` owns the cross-family exports (versions, capabilities, the kernel finder), each
# enabled capability's `src/capabilities/<capability>.c` defines that capability's kernels once, and each
# `src/dispatch/<family>.c` holds its family's lists, dispatch points and finder. Globbed, so a new unit needs no entry;
# WebAssembly enables its capabilities through STRINGZILLA_MARCH, so its units follow the platform, and the Metal
# unit joins below, with its own frameworks, beside the CUDA and ROCm ones.
file(
    GLOB stringzilla_globbed_units_ CONFIGURE_DEPENDS
    RELATIVE ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src/capabilities/*.c ${PROJECT_SOURCE_DIR}/src/dispatch/*.c
)
# A GPU vendor the build lacks still exports its device queries, each answering `sz_missing_gpu_k`.
set(stringzilla_shim_sources_
    src/stringzilla.c $<$<NOT:$<BOOL:${STRINGZILLA_CUDA_ARCH}>>:src/missing/cuda.c>
    $<$<NOT:$<BOOL:${STRINGZILLA_ROCM_ARCH}>>:src/missing/rocm.c>
    $<$<NOT:$<BOOL:${STRINGZILLA_METAL_ARCH}>>:src/missing/metal.c>
)
foreach (unit_ IN LISTS stringzilla_globbed_units_)
    if (unit_ MATCHES "^src/capabilities/([a-z0-9]+)")
        set(capability_ ${CMAKE_MATCH_1})
        if (NOT capability_ STREQUAL "serial"
            AND NOT (stringzilla_arch_wasm_ AND capability_ MATCHES "^v128")
            AND NOT stringzilla_target_${capability_}_compiled
        )
            continue()
        endif ()
    endif ()
    list(APPEND stringzilla_shim_sources_ ${unit_})
endforeach ()

# Defines `stringzilla_shared` or `stringzilla_static` over the sources that follow.
function (stringzilla_add_library target_ public_name_ library_type_)
    add_library(${target_} ${library_type_} ${ARGN})

    # The library, unlike the headers, may use C11: `src/stringzilla.c` caches detection in a <stdatomic.h> atomic, which
    # MSVC gates behind a flag.
    target_compile_features(${target_} PRIVATE c_std_11)
    target_compile_options(${target_} PRIVATE $<$<COMPILE_LANG_AND_ID:C,MSVC>:/experimental:c11atomics>)

    # The dispatch units share the private `src/dispatch.h`.
    target_include_directories(${target_} PRIVATE ${PROJECT_SOURCE_DIR}/src)

    # Only `STRINGZILLA_API` functions leave the library; Windows exports every symbol, as it spells no `__declspec`.
    set_target_properties(
        ${target_}
        PROPERTIES C_VISIBILITY_PRESET hidden
                   CXX_VISIBILITY_PRESET hidden
                   CUDA_VISIBILITY_PRESET hidden
                   WINDOWS_EXPORT_ALL_SYMBOLS ON
    )

    set_target_properties(${target_} PROPERTIES EXPORT_NAME ${public_name_})
    target_compile_options(
        ${target_} INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
    )

    # `SOVERSION` carries the major alone - the only break the C ABI admits - so it tracks the project rather than
    # sitting at a literal that stopped matching four majors ago.
    set_target_properties(
        ${target_}
        PROPERTIES VERSION ${PROJECT_VERSION}
                   SOVERSION ${PROJECT_VERSION_MAJOR}
                   POSITION_INDEPENDENT_CODE ON
    )

    # The units hold the directory's architecture floor, and the dispatch points pick each SIMD capability by the mask
    # each call passes: every capability the toolchain compiles, which `sz_capabilities_enabled_cpu` masks to the CPU's.
    stringzilla_set_compiler_flags(${target_} "")
    target_link_libraries(${target_} PRIVATE $<BUILD_INTERFACE:stringzilla_cpu_capabilities_compiled>)

endfunction ()

# The dispatch core as an archive, which the tests, the benchmarks, and the Go and Python bindings link, and as a
# shared library, which WebAssembly, without a dynamic loader, skips. Without `STRINGZILLA_BUILD_LIBRARIES`, they build only for the targets that
# link them.
if (NOT STRINGZILLA_BUILD_LIBRARIES)
    set(stringzilla_library_exclusion_ EXCLUDE_FROM_ALL)
endif ()
stringzilla_add_library(stringzilla_static static STATIC ${stringzilla_library_exclusion_} ${stringzilla_shim_sources_})
if (stringzilla_arch_wasm_)
    set(stringzilla_libraries_ stringzilla_static)
else ()
    # Both compile alike, so the shared library links the archive's objects, except where sanitizers, a monoversioned
    # build's link-time optimization, or MSVC's debug checks apply to the archive alone.
    set(shared_sources_ $<TARGET_OBJECTS:stringzilla_static>)
    if (MSVC
        OR NOT STRINGZILLA_MULTIVERSIONED
        OR NOT STRINGZILLA_BUILD_SANITIZERS STREQUAL "off"
    )
        set(shared_sources_ ${stringzilla_shim_sources_})
    endif ()
    stringzilla_add_library(stringzilla_shared shared SHARED ${stringzilla_library_exclusion_} ${shared_sources_})
    set(stringzilla_libraries_ stringzilla_static stringzilla_shared)
endif ()

foreach (library_ IN LISTS stringzilla_libraries_)
    target_compile_definitions(${library_} PRIVATE "STRINGZILLA_WITH_LIBC=${stringzilla_with_libc_}")
    target_compile_definitions(${library_} PRIVATE ${stringzilla_selection_definitions_})
    target_link_libraries(${library_} PUBLIC stringzilla_abi)
    target_include_directories(${library_} PRIVATE ${PROJECT_SOURCE_DIR}/include)

    # Force aggressive inlining for SHA-256 functions to avoid stack overflow in Go CGO (-mno-red-zone) The SHA-256
    # block processor has ~200-350 instructions and must be inlined to avoid nested stack frames
    target_compile_options(
        ${library_}
        PRIVATE
            "$<$<COMPILE_LANG_AND_ID:C,GNU>:--param=max-inline-insns-single=2000;--param=max-inline-insns-auto=2000>"
            "$<$<COMPILE_LANG_AND_ID:C,GNU>:-finline-functions;-fno-inline-functions-called-once>"
            "$<$<COMPILE_LANG_AND_ID:C,Clang,AppleClang>:-mllvm;-inline-threshold=2000;-finline-functions>"
    )

    # MSVC ARM64: <intrin.h> pulls in <winnt.h>, which needs `_ARM64_`, and the Visual Studio generator scikit-build-core
    # picks leaves it undefined for C targets. Public, so the binding units that include the headers see it too.
    if (MSVC AND stringzilla_arch_arm64_)
        target_compile_definitions(${library_} PUBLIC _ARM64_)
    endif ()
endforeach ()

add_subdirectory(cpp)

# The export set's names, which an installed core defines instead of this tree, so the bindings wrap it unchanged.
# Seeded from the environment at the first configure, as `build.rs` reads it, so `cmake-js` and wheels honour it.
set(STRINGZILLA_LIBRARY_DIR
    "$ENV{STRINGZILLA_LIBRARY_DIR}"
    CACHE PATH "The lib/ of an installed portable core, which bindings wrap instead of a build"
)
if (STRINGZILLA_LIBRARY_DIR)
    find_package(stringzilla CONFIG REQUIRED PATHS "${STRINGZILLA_LIBRARY_DIR}/cmake/stringzilla" NO_DEFAULT_PATH)
else ()
    add_library(stringzilla::abi ALIAS stringzilla_abi)
    add_library(stringzilla::types ALIAS stringzilla_types)
    add_library(stringzilla::header ALIAS stringzilla_header)
    add_library(stringzilla::cpp ALIAS stringzilla_cpp)
    add_library(stringzilla::static ALIAS stringzilla_static)
    if (TARGET stringzilla_shared)
        add_library(stringzilla::shared ALIAS stringzilla_shared)
    endif ()
endif ()

# A monoversioned build folds each dispatch table to the kernel of the best enabled capability implementing its
# operation. Its static archive links as bitcode, so the folded tables leave the kernels they skip out of the products'
# links; any other static archive ships machine code any toolchain, cGo included, can link. MSVC's `/GL` objects hide
# the symbols `WINDOWS_EXPORT_ALL_SYMBOLS` must list.
if (NOT STRINGZILLA_MULTIVERSIONED)
    foreach (library_ IN LISTS stringzilla_libraries_)
        target_compile_definitions(${library_} PRIVATE STRINGZILLA_MULTIVERSIONED=0)
    endforeach ()
    include(CheckIPOSupported)
    check_ipo_supported(RESULT stringzilla_ipo_supported_ OUTPUT stringzilla_ipo_support_output_)
    if (stringzilla_ipo_supported_ AND NOT MSVC)
        set_target_properties(stringzilla_static PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
        # Its objects are bitcode, so every link that takes them must optimize at link time too.
        target_link_options(stringzilla_static INTERFACE ${CMAKE_C_COMPILE_OPTIONS_IPO} ${CMAKE_C_LINK_OPTIONS_IPO})
    else ()
        message(STATUS "Link-time optimization not available: ${stringzilla_ipo_support_output_}")
    endif ()
endif ()

# Adds one GPU unit, like `src/capabilities/cuda.cu`, to the archive and the shared library: compiled for `codes_` alone,
# without the CPU capabilities and with its vendor's `capabilities_` target, and linked with the runtime libraries that
# follow. A unit without codes to compile is skipped. The libraries' host units link the same target, whose vendor flag
# makes the dispatch lists name the unit's kernels, and the per-device `sz_capabilities_compiled_<vendor>` asks the
# runtime whether it loads the unit's probe kernel.
function (stringzilla_add_gpu_unit source_ codes_ capabilities_)
    if (NOT codes_)
        return()
    endif ()
    get_filename_component(unit_ "${source_}" NAME_WE)
    add_library(stringzilla_${unit_}_ OBJECT ${source_})
    target_include_directories(
        stringzilla_${unit_}_ PRIVATE ${PROJECT_SOURCE_DIR}/c ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src
    )
    set_target_properties(
        stringzilla_${unit_}_
        PROPERTIES POSITION_INDEPENDENT_CODE ON
                   C_VISIBILITY_PRESET hidden
                   CUDA_VISIBILITY_PRESET hidden
                   HIP_VISIBILITY_PRESET hidden
                   CUDA_SEPARABLE_COMPILATION OFF
                   CUDA_ARCHITECTURES "${codes_}"
                   HIP_ARCHITECTURES "${codes_}"
    )
    stringzilla_set_compiler_flags(stringzilla_${unit_}_ "")
    target_compile_definitions(stringzilla_${unit_}_ PRIVATE "STRINGZILLA_WITH_LIBC=1")
    target_compile_definitions(stringzilla_${unit_}_ PRIVATE ${stringzilla_selection_definitions_})
    # A monoversioned build links the host side as bitcode too, but only bitcode the C units' compiler can read back.
    if (NOT STRINGZILLA_MULTIVERSIONED
        AND stringzilla_ipo_supported_
        AND CMAKE_CUDA_HOST_COMPILER_ID STREQUAL CMAKE_C_COMPILER_ID
        AND CMAKE_CUDA_HOST_COMPILER_VERSION STREQUAL CMAKE_C_COMPILER_VERSION
    )
        if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
            target_compile_options(stringzilla_${unit_}_ PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-flto=thin>")
        elseif (CMAKE_C_COMPILER_ID STREQUAL "GNU")
            target_compile_options(stringzilla_${unit_}_ PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-flto>")
        endif ()
    endif ()
    target_link_libraries(stringzilla_${unit_}_ PRIVATE stringzilla_cpu_capabilities_disabled_ ${capabilities_} ${ARGN})
    foreach (library_ IN LISTS stringzilla_libraries_)
        target_sources(${library_} PRIVATE $<TARGET_OBJECTS:stringzilla_${unit_}_>)
        target_link_libraries(
            ${library_}
            PRIVATE $<BUILD_INTERFACE:${capabilities_}>
            PUBLIC ${ARGN}
        )
    endforeach ()
endfunction ()

if (STRINGZILLA_CUDA_ARCH)
    # One unit per tier, compiled only for the codes running it, so no cubin carries another tier's kernels.
    # A capability switched off keeps its unit out, as no code then carries its kernels.
    set(stringzilla_ampere_unit_codes_)
    set(stringzilla_hopper_unit_codes_)
    set(stringzilla_blackwell_unit_codes_)
    if (stringzilla_target_ampere_compiled)
        stringzilla_select_gpu_codes(
            stringzilla_ampere_unit_codes_ "${stringzilla_cuda_resolved_architectures_}"
            "${stringzilla_target_ampere_architectures}"
        )
    endif ()
    if (stringzilla_target_hopper_compiled)
        stringzilla_select_gpu_codes(
            stringzilla_hopper_unit_codes_ "${stringzilla_cuda_resolved_architectures_}"
            "${stringzilla_target_hopper_architectures}"
        )
    endif ()
    if (stringzilla_target_blackwell_compiled)
        stringzilla_select_gpu_codes(
            stringzilla_blackwell_unit_codes_ "${stringzilla_cuda_resolved_architectures_}"
            "${stringzilla_target_blackwell_architectures}"
        )
    endif ()
    string(REGEX REPLACE "-(real|virtual)" "" stringzilla_cuda_codes_ "${stringzilla_cuda_resolved_architectures_}")
    stringzilla_select_gpu_codes(
        stringzilla_cuda_unit_codes_ "${stringzilla_cuda_resolved_architectures_}" "${stringzilla_cuda_codes_}"
    )
    # The runtime CMake's own `CMAKE_CUDA_RUNTIME_LIBRARY` names, so a consumer keeping the runtime inside its shared
    # library sets it to Static before adding this directory and inherits the static archive.
    set(stringzilla_cuda_runtime_ CUDA::cudart)
    if (CMAKE_CUDA_RUNTIME_LIBRARY STREQUAL "Static")
        set(stringzilla_cuda_runtime_ CUDA::cudart_static)
    endif ()
    stringzilla_add_gpu_unit(
        src/capabilities/cuda.cu "${stringzilla_cuda_unit_codes_}" stringzilla_cuda_capabilities_compiled_
        ${stringzilla_cuda_runtime_}
    )
    stringzilla_add_gpu_unit(
        src/capabilities/ampere.cu "${stringzilla_ampere_unit_codes_}" stringzilla_cuda_capabilities_compiled_
        ${stringzilla_cuda_runtime_}
    )
    stringzilla_add_gpu_unit(
        src/capabilities/hopper.cu "${stringzilla_hopper_unit_codes_}" stringzilla_cuda_capabilities_compiled_
        ${stringzilla_cuda_runtime_}
    )
    stringzilla_add_gpu_unit(
        src/capabilities/blackwell.cu "${stringzilla_blackwell_unit_codes_}" stringzilla_cuda_capabilities_compiled_
        ${stringzilla_cuda_runtime_}
    )
endif ()
if (STRINGZILLA_ROCM_ARCH)
    # One unit per tier, compiled only for the targets running it, so no code object carries another tier's kernels.
    set(stringzilla_cdna3_unit_codes_)
    set(stringzilla_cdna4_unit_codes_)
    set(stringzilla_cdna5_unit_codes_)
    if (stringzilla_target_cdna3_compiled)
        stringzilla_select_gpu_codes(
            stringzilla_cdna3_unit_codes_ "${stringzilla_rocm_resolved_architectures_}"
            "${stringzilla_target_cdna3_architectures}"
        )
    endif ()
    if (stringzilla_target_cdna4_compiled)
        stringzilla_select_gpu_codes(
            stringzilla_cdna4_unit_codes_ "${stringzilla_rocm_resolved_architectures_}"
            "${stringzilla_target_cdna4_architectures}"
        )
    endif ()
    if (stringzilla_target_cdna5_compiled)
        stringzilla_select_gpu_codes(
            stringzilla_cdna5_unit_codes_ "${stringzilla_rocm_resolved_architectures_}"
            "${stringzilla_target_cdna5_architectures}"
        )
    endif ()
    stringzilla_add_gpu_unit(
        src/capabilities/rocm.hip "${stringzilla_rocm_resolved_architectures_}" stringzilla_rocm_capabilities_compiled_
        hip::host
    )
    stringzilla_add_gpu_unit(
        src/capabilities/cdna3.hip "${stringzilla_cdna3_unit_codes_}" stringzilla_rocm_capabilities_compiled_ hip::host
    )
    stringzilla_add_gpu_unit(
        src/capabilities/cdna4.hip "${stringzilla_cdna4_unit_codes_}" stringzilla_rocm_capabilities_compiled_ hip::host
    )
    stringzilla_add_gpu_unit(
        src/capabilities/cdna5.hip "${stringzilla_cdna5_unit_codes_}" stringzilla_rocm_capabilities_compiled_ hip::host
    )
endif ()
if (STRINGZILLA_METAL_ARCH)
    # Metal compiles on the device, so its codes name the families the unit serves.
    stringzilla_add_gpu_unit(
        src/capabilities/metal.c
        "${stringzilla_metal_resolved_architectures_}"
        stringzilla_metal_capabilities_compiled_
        "-framework Metal"
        "-framework Foundation"
        "$<$<PLATFORM_ID:Darwin>:-framework IOKit>"
        "$<$<PLATFORM_ID:Darwin>:-framework CoreFoundation>"
    )
    target_compile_options(stringzilla_metal_ PRIVATE ${stringzilla_embed_options_})
    foreach (library_ IN LISTS stringzilla_libraries_)
        target_compile_options(${library_} PUBLIC ${stringzilla_embed_options_})
    endforeach ()
endif ()

# The `stringzilla` extension module, which scikit-build-core builds and packages from `pyproject.toml`, installed at the
# wheel's root, where `import stringzilla` finds it.
if (STRINGZILLA_BUILD_PYTHON)
    # scikit-build-core names the stable-ABI component for GIL interpreters and leaves it empty for free-threaded ones.
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
    if (SKBUILD_SABI_VERSION)
        set(stringzilla_python_sabi_ USE_SABI ${SKBUILD_SABI_VERSION})
    endif ()
    find_package(OpenMP COMPONENTS C)
    find_package(Threads REQUIRED)
    python_add_library(
        stringzilla_python
        MODULE
        WITH_SOABI
        ${stringzilla_python_sabi_}
        python/stringzilla/stringzilla.c
        python/stringzilla/shared.c
        python/stringzilla/file.c
        python/stringzilla/string.c
        python/stringzilla/strings.c
        python/stringzilla/hash.c
        python/stringzilla/cipher.c
        python/stringzilla/compare.c
        python/stringzilla/find.c
        python/stringzilla/sort.c
        python/stringzilla/intersect.c
        python/stringzilla/levenshtein.c
        python/stringzilla/ngrams.c
        python/stringzilla/substrings.c
        python/stringzilla/regex.c
        python/stringzilla/subdocuments.c
        python/stringzilla/utf8_runes.c
        python/stringzilla/utf8_tokens.c
        python/stringzilla/utf8_boundaries.c
        python/stringzilla/utf8_wordbreaks.c
        python/stringzilla/utf8_graphemes.c
        python/stringzilla/utf8_sentences.c
        python/stringzilla/utf8_linebreaks.c
        python/stringzilla/utf8_uncased_fold.c
        python/stringzilla/utf8_uncased.c
        python/stringzilla/utf8_normalize.c
        src/parallel.c
    )
    set_target_properties(stringzilla_python PROPERTIES OUTPUT_NAME stringzilla)
    target_compile_features(stringzilla_python PRIVATE c_std_11)
    target_include_directories(stringzilla_python PRIVATE src)
    # Strict C11 hides `mmap` from glibc and musl headers included ahead of <Python.h>; 32-bit glibc also needs 64-bit
    # `off_t` ahead of <sys/stat.h> so `fstat` reports large file sizes instead of failing with `EOVERFLOW`.
    target_compile_definitions(stringzilla_python PRIVATE $<$<PLATFORM_ID:Linux>:_GNU_SOURCE>)
    if (CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
        target_compile_definitions(stringzilla_python PRIVATE _FILE_OFFSET_BITS=64)
    endif ()
    # The object types fill CPython's slots and pass through its `PyObject *` parameters uncast, which GCC 14 and Clang
    # 16 reject by default.
    target_compile_options(
        stringzilla_python PRIVATE $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wno-incompatible-pointer-types>
                                   $<$<C_COMPILER_ID:Clang,AppleClang>:-Wno-incompatible-function-pointer-types>
    )
    target_link_libraries(
        stringzilla_python PRIVATE stringzilla::static Threads::Threads
                                   $<$<AND:$<BOOL:${OpenMP_C_FOUND}>,$<PLATFORM_ID:Linux,FreeBSD>>:OpenMP::OpenMP_C>
    )
    # The module's one export is its init function; the static library's kernels stay inside it.
    set_target_properties(stringzilla_python PROPERTIES C_VISIBILITY_PRESET hidden)
    if (APPLE)
        target_link_options(stringzilla_python PRIVATE "LINKER:-exported_symbol,_PyInit_stringzilla")
    elseif (NOT WIN32) # ? PE exports only what `dllexport` marks, and MinGW `lld` rejects the flag
        target_link_options(stringzilla_python PRIVATE "LINKER:--exclude-libs,ALL")
    endif ()
    install(
        TARGETS stringzilla_python
        DESTINATION .
        COMPONENT stringzilla_python
    )
    # Type checkers skip a bare `.pyi` beside a single-file module, so the stubs ship as a PEP 561 stub package.
    install(
        FILES python/stringzilla.pyi
        DESTINATION stringzilla-stubs
        RENAME __init__.pyi
        COMPONENT stringzilla_python
    )
endif ()

# The `stringzilla.node` addon, which cmake-js builds from `package.json`. It stays off
# `stringzilla_set_compiler_flags`, whose output directories would move the Windows addon and whose warnings and
# sanitizers belong to the tests.
if (STRINGZILLA_BUILD_NODE)
    if (NOT CMAKE_JS_INC)
        message(FATAL_ERROR "The Node addon is built by cmake-js, which supplies the headers and import library")
    endif ()
    find_package(OpenMP COMPONENTS C)
    find_package(Threads REQUIRED)
    # `CMAKE_JS_SRC` is the Windows delay-load hook and empty everywhere else.
    add_library(stringzilla_node SHARED javascript/stringzilla.c src/parallel.c ${CMAKE_JS_SRC})
    set_target_properties(
        stringzilla_node
        PROPERTIES PREFIX ""
                   SUFFIX ".node"
                   OUTPUT_NAME stringzilla
    )
    target_compile_features(stringzilla_node PRIVATE c_std_11)
    target_include_directories(stringzilla_node PRIVATE src)
    target_include_directories(stringzilla_node PRIVATE ${CMAKE_JS_INC})
    # The BigInt conversions need Node-API 6.
    target_compile_definitions(stringzilla_node PRIVATE NAPI_VERSION=8)
    target_link_libraries(
        stringzilla_node PRIVATE stringzilla::static ${CMAKE_JS_LIB} Threads::Threads
                                 $<$<AND:$<BOOL:${OpenMP_C_FOUND}>,$<PLATFORM_ID:Linux,FreeBSD>>:OpenMP::OpenMP_C>
    )
endif ()

# The JavaScript module of the `stringzilla/wasm` entries, a loader and a `.wasm` binary named after the address width and
# the one SIMD capability they carry. A dispatch point missing here is missing from `javascript/stringzilla-wasm.ts` too.
if (CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(stringzilla_wasm_exports_
        _malloc
        _free
        _realloc
        _sz_find_best
        _sz_rfind_best
        _sz_find_byte_best
        _sz_rfind_byte_best
        _sz_find_byteset_best
        _sz_rfind_byteset_best
        _sz_equal_best
        _sz_order_best
        _sz_bytesum_best
        _sz_hash_best
        _sz_hash_state_init_best
        _sz_hash_state_update_best
        _sz_hash_state_digest_best
        _sz_sha256_state_init_best
        _sz_sha256_state_update_best
        _sz_sha256_state_digest_best
        _sz_utf8_count_best
        _sz_utf8_seek_best
        _sz_utf8_uncased_fold_best
        _sz_utf8_uncased_needle_init_best
        _sz_utf8_uncased_search_best
        _sz_utf8_normalize_best
        _sz_utf8_find_denormalized_best
        _sz_utf8_wordbreaks_best
        _sz_utf8_graphemes_best
        _sz_utf8_sentences_best
        _sz_utf8_linebreaks_best
        _sz_levenshtein_engine_init
        _sz_levenshtein_engine_free
        _sz_levenshtein_distances
        _sz_levenshtein_distances_workspace
        _sz_ngrams_engine_init
        _sz_ngrams_engine_free
        _sz_ngrams_overlaps
        _sz_ngrams_overlaps_workspace
        _sz_ngrams_sketches
        _sz_ngrams_sketches_workspace
        _sz_substrings_engine_init
        _sz_substrings_engine_free
        _sz_substrings_workspace
        _sz_substrings_contains
        _sz_substrings_counts
        _sz_substrings_find
        _sz_substrings_replace
        _sz_regex_engine_init
        _sz_regex_engine_free
        _sz_regex_workspace
        _sz_regex_contains
        _sz_regex_counts
        _sz_regex_find
        _sz_regex_replace
        _sz_regex_extract
        _sz_subdocuments_engine_init
        _sz_subdocuments_engine_free
        _sz_subdocuments_workspace
        _sz_subdocuments_contains
        _sz_subdocuments_counts
        _sz_subdocuments_find
        _sz_capabilities_detected_cpu
        _sz_capabilities_compiled_cpu
        _sz_capabilities_enabled_cpu
        _sz_capabilities_name
        _sz_status_name
        _sz_wasm_hash_state_bytes
        _sz_wasm_sha256_state_bytes
        _sz_wasm_utf8_uncased_needle_bytes
        _sz_wasm_utf8_find_malformed
        _sz_wasm_utf8_normalize_target_capacity
        _sz_wasm_levenshtein_engine_bytes
        _sz_wasm_ngrams_engine_bytes
        _sz_wasm_substrings_engine_bytes
        _sz_wasm_regex_engine_bytes
        _sz_wasm_subdocuments_engine_bytes
        _sz_wasm_levenshtein_engine_tables
        _sz_wasm_ngrams_engine_tables
        _sz_wasm_substrings_engine_tables
        _sz_wasm_regex_engine_tables
        _sz_wasm_subdocuments_engine_tables
        _sz_wasm_strings_view_bytes
        _sz_wasm_strings_from_tape
        _sz_wasm_strings_longest
        _sz_wasm_workspace_bytes
        _sz_wasm_workspace_fastest_bytes
        _sz_wasm_substrings_bm25_scores
    )

    add_executable(stringzilla_wasm ${stringzilla_library_exclusion_} javascript/stringzilla-wasm.c)
    set_target_properties(
        stringzilla_wasm PROPERTIES SUFFIX ".js" OUTPUT_NAME
                                                 "stringzilla-${CMAKE_SYSTEM_PROCESSOR}-${stringzilla_wasm_simd_}"
    )
    target_compile_features(stringzilla_wasm PRIVATE c_std_11)
    target_link_libraries(stringzilla_wasm PRIVATE stringzilla::static)
    # The module only answers calls, so its `main` needs no worker of its own and never ends the runtime.
    target_link_options(
        stringzilla_wasm
        PRIVATE
        "SHELL:-sEXPORT_ES6 -sMODULARIZE -sEXPORT_NAME=StringZillaModule"
        "SHELL:-sENVIRONMENT=web,worker,node"
        "SHELL:-sEXPORTED_FUNCTIONS=_main,$<JOIN:${stringzilla_wasm_exports_},$<COMMA>>"
        "SHELL:-sEXPORTED_RUNTIME_METHODS=wasmMemory"
        "SHELL:-sPROXY_TO_PTHREAD=0 -sEXIT_RUNTIME=0"
        "SHELL:-sSTACK_SIZE=1MB -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=$<IF:$<EQUAL:${CMAKE_SIZEOF_VOID_P},8>,16GB,2GB>"
    )
endif ()

# Tests and benchmarks come after the libraries so they link the precompiled archives rather than recompiling.
if (STRINGZILLA_BUILD_BENCH)
    # The family files time the dispatch points against the standard baselines, and each `cross_<arch>.cpp` times its
    # architecture's kernels by name, one section per capability, against the serial ones.
    set(stringzilla_cross_bench_sources_
        bench/cross_serial.cpp
        bench/cross_x8664.cpp
        bench/cross_arm64.cpp
        bench/cross_riscv64.cpp
        bench/cross_loongarch64.cpp
        bench/cross_ppc64.cpp
        bench/cross_wasm.cpp
    )
    set(stringzilla_cpu_bench_sources_
        bench/main.cpp
        bench/find.cpp
        bench/token.cpp
        bench/sort.cpp
        bench/strings.cpp
        bench/cipher.cpp
        bench/container.cpp
        bench/levenshtein.cpp
        bench/ngrams.cpp
        bench/substrings.cpp
        bench/regex.cpp
        bench/subdocuments.cpp
        bench/utf8_traverse.cpp
        bench/utf8_scan.cpp
        bench/utf8_segment.cpp
        bench/utf8_normalize.cpp
        bench/utf8_uncased.cpp
        ${stringzilla_cross_bench_sources_}
    )
    if (NOT stringzilla_FAMILIES_left_out_)
        stringzilla_add_cpu_launcher(stringzilla_bench stringzilla_cpp COMPILE ${stringzilla_cpu_bench_sources_})
        # Header-only builds have no dispatch points to time, but their kernels compile inline, which also reaches the
        # private helpers the library keeps to itself, like the SIMD sorts of pgrams.
        stringzilla_add_cpu_launcher(
            stringzilla_cpu_header_bench stringzilla_header COMPILE bench/main.cpp ${stringzilla_cross_bench_sources_}
        )
    endif ()

endif ()

if (STRINGZILLA_BUILD_TEST AND stringzilla_FAMILIES_left_out_)
    # A build leaving families out runs only the public-ABI check, as the suites call left-out tier kernels.
    stringzilla_add_cpu_launcher(stringzilla_family_test stringzilla_static SERIAL test/family_selection.cpp)
    target_compile_definitions(stringzilla_family_test PRIVATE ${stringzilla_selection_definitions_})
    add_test(NAME stringzilla_family_test COMMAND stringzilla_family_test)
elseif (STRINGZILLA_BUILD_TEST)
    # The family files test the dispatch points and `stringzilla.hpp`, and each `cross_<arch>.cpp` holds its
    # architecture's kernels to the serial ones, a section per capability, skipping those this CPU lacks.
    set(stringzilla_cross_test_sources_
        test/cross_serial.cpp
        test/cross_x8664.cpp
        test/cross_arm64.cpp
        test/cross_riscv64.cpp
        test/cross_loongarch64.cpp
        test/cross_ppc64.cpp
        test/cross_wasm.cpp
    )
    set(stringzilla_cpu_test_sources_
        test/main_cpu.cpp
        test/hash.cpp
        test/cipher.cpp
        test/sort.cpp
        test/levenshtein.cpp
        test/ngrams.cpp
        test/substrings.cpp
        test/regex.cpp
        test/subdocuments.cpp
        test/string.cpp
        test/find.cpp
        test/utf8_runes.cpp
        test/utf8_tokens.cpp
        test/utf8_wordbreaks.cpp
        test/utf8_graphemes.cpp
        test/utf8_sentences.cpp
        test/utf8_linebreaks.cpp
        test/utf8_normalize.cpp
        test/utf8_uncased.cpp
        ${stringzilla_cross_test_sources_}
    )

    stringzilla_add_cpu_launcher(stringzilla_test stringzilla_cpp COMPILE ${stringzilla_cpu_test_sources_})
    add_test(NAME stringzilla_test COMMAND stringzilla_test)
    # The tile scheduler the bindings share, on every thread count, under whatever sanitizer the build enables.
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "WASI")
        find_package(Threads REQUIRED)
        add_executable(stringzilla_parallel_test test/parallel.cpp src/parallel.c)
        stringzilla_set_compiler_flags(stringzilla_parallel_test 23)
        target_include_directories(stringzilla_parallel_test PRIVATE src)
        target_link_libraries(stringzilla_parallel_test PRIVATE stringzilla_cpp fmt::fmt Threads::Threads)
        add_test(NAME stringzilla_parallel_test COMMAND stringzilla_parallel_test)
    endif ()
    if (STRINGZILLA_BUILD_LIBRARIES AND TARGET stringzilla_shared)
        stringzilla_add_cpu_launcher(stringzilla_shared_test stringzilla_shared SERIAL ${stringzilla_cpu_test_sources_})
        # The SDK's verbs reach the shared library, which `stringzilla::cpp` would swap for the archive.
        target_include_directories(stringzilla_shared_test PRIVATE ${PROJECT_SOURCE_DIR}/cpp)
        target_link_libraries(stringzilla_shared_test PRIVATE stringzilla_types)
        add_test(NAME stringzilla_shared_test COMMAND stringzilla_shared_test)
    endif ()
    # The family files drive `stringzilla.hpp`, which always goes through the library, so the header-only test keeps
    # the kernel cross-checks and the dispatch-point stubs.
    stringzilla_add_cpu_launcher(
        stringzilla_cpu_header_test stringzilla_header COMPILE test/main_cpu.cpp ${stringzilla_cross_test_sources_}
    )
    add_test(NAME stringzilla_cpu_header_test COMMAND stringzilla_cpu_header_test)
    if (STRINGZILLA_CUDA_ARCH)
        add_executable(stringzilla_cuda_header_test test/header_cuda.cu test/header_cuda_streams.cu)
        stringzilla_set_compiler_flags(stringzilla_cuda_header_test 23)
        target_link_libraries(
            stringzilla_cuda_header_test PRIVATE stringzilla_cpu_capabilities_disabled_ stringzilla_header
        )
        add_test(NAME stringzilla_cuda_header_test COMMAND stringzilla_cuda_header_test)
        set_tests_properties(stringzilla_cuda_header_test PROPERTIES SKIP_RETURN_CODE 77)
    endif ()
    if (STRINGZILLA_ROCM_ARCH)
        add_executable(stringzilla_rocm_header_test test/header_rocm.hip test/header_rocm_streams.hip)
        stringzilla_set_compiler_flags(stringzilla_rocm_header_test 23)
        target_link_libraries(
            stringzilla_rocm_header_test PRIVATE stringzilla_cpu_capabilities_disabled_ stringzilla_header hip::host
        )
        add_test(NAME stringzilla_rocm_header_test COMMAND stringzilla_rocm_header_test)
        set_tests_properties(stringzilla_rocm_header_test PROPERTIES SKIP_RETURN_CODE 77)
    endif ()

endif ()

# The GPU rows of each suite: a vendor this build compiles takes its own language, otherwise its unit compiles away as
# C++, as every `cross_*` family does off its platform.
if (NOT STRINGZILLA_CUDA_ARCH)
    set_source_files_properties(bench/cross_cuda.cu test/cross_cuda.cu PROPERTIES LANGUAGE CXX)
endif ()
if (NOT STRINGZILLA_ROCM_ARCH)
    set_source_files_properties(bench/cross_rocm.hip test/cross_rocm.hip PROPERTIES LANGUAGE CXX)
endif ()
foreach (suite_ bench test)
    if (NOT TARGET stringzilla_${suite_})
        continue()
    endif ()
    stringzilla_add_gpu_suite(
        stringzilla_cuda_${suite_}_ ${suite_}/cross_cuda.cu "${STRINGZILLA_CUDA_ARCH}"
        stringzilla_cuda_capabilities_compiled_
    )
    stringzilla_add_gpu_suite(
        stringzilla_rocm_${suite_}_ ${suite_}/cross_rocm.hip "${STRINGZILLA_ROCM_ARCH}"
        stringzilla_rocm_capabilities_compiled_
    )
    stringzilla_add_gpu_suite(
        stringzilla_metal_${suite_}_ ${suite_}/cross_metal.cpp "${STRINGZILLA_METAL_ARCH}"
        stringzilla_metal_capabilities_compiled_
    )
    set(units_ $<TARGET_OBJECTS:stringzilla_cuda_${suite_}_> $<TARGET_OBJECTS:stringzilla_rocm_${suite_}_>
               $<TARGET_OBJECTS:stringzilla_metal_${suite_}_>
    )
    target_sources(stringzilla_${suite_} PRIVATE ${units_})
    if (suite_ STREQUAL "test" AND TARGET stringzilla_shared_test)
        target_sources(stringzilla_shared_test PRIVATE ${units_})
    endif ()
    # The CUDA suite traces warmed rounds through CUPTI, which its objects bring into every test binary.
    if (suite_ STREQUAL "test" AND STRINGZILLA_CUDA_ARCH)
        target_link_libraries(stringzilla_cuda_test_ PRIVATE CUDA::cupti)
        foreach (test_ stringzilla_test stringzilla_shared_test)
            if (TARGET ${test_})
                target_link_libraries(${test_} PRIVATE CUDA::cupti)
            endif ()
        endforeach ()
    endif ()
endforeach ()

# Benchmarks time kernels that cannot fail inside their loops, so they drop the statuses instead of branching on them.
# Set per source, as those options follow the warning flags the targets link and so are not overridden by them.
set_property(
    SOURCE ${stringzilla_cpu_bench_sources_} bench/main.cpp bench/cross_cuda.cu bench/cross_rocm.hip
           bench/cross_metal.cpp
    APPEND
    PROPERTY COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/wd4834,-Wno-unused-value;-Wno-unused-result>"
)

include(cmake/stringzilla_install.cmake)
