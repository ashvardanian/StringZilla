# cmake/stringzilla_compiler_flags.cmake — per-target compiler-flag helpers shared by every StringZilla target:
# warnings, optimization, standards, sanitizers and coverage. The architecture floor is directory-wide, in
# `cmake/stringzilla_platform.cmake`.
# Included after the option block: the warnings read `STRINGZILLA_WERROR`, and the helpers read
# `STRINGZILLA_BUILD_SANITIZERS` and `STRINGZILLA_BUILD_COVERAGE` at call time.

# Flags follow each source's language and compiler, as one target may mix C, C++, CUDA and HIP. `COMPILE_LANG_AND_ID`
# takes one language, hence the `OR`s; "GCC-style" means every compiler but MSVC and NVCC.
set(stringzilla_gnu_ "$<OR:$<COMPILE_LANG_AND_ID:C,GNU>,$<COMPILE_LANG_AND_ID:CXX,GNU>>")
set(stringzilla_clang_
    "$<OR:$<COMPILE_LANG_AND_ID:C,Clang,AppleClang>,$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>,$<COMPILE_LANG_AND_ID:HIP,Clang>>"
)
set(stringzilla_msvc_ "$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>")
set(stringzilla_nvcc_ "$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>")
set(stringzilla_gcc_style_ "$<NOT:$<OR:${stringzilla_msvc_},${stringzilla_nvcc_}>>")
set(stringzilla_clang_link_
    "$<OR:$<LINK_LANG_AND_ID:C,Clang,AppleClang>,$<LINK_LANG_AND_ID:CXX,Clang,AppleClang>,$<LINK_LANG_AND_ID:HIP,Clang>>"
)
set(stringzilla_msvc_link_ "$<OR:$<LINK_LANG_AND_ID:C,MSVC>,$<LINK_LANG_AND_ID:CXX,MSVC>>")
set(stringzilla_gcc_style_link_ "$<NOT:$<OR:${stringzilla_msvc_link_},$<LINK_LANG_AND_ID:CUDA,NVIDIA>>>")

# Maximum warnings level, linked by every target `stringzilla_set_compiler_flags` configures, so fetched dependencies
# build with their own flags. MSVC uses numeric values: > 4068 for "unknown pragmas", > 4146 for "unary minus operator
# applied to unsigned type".
add_library(stringzilla_warnings INTERFACE)
# `-Wno-error=array-bounds`: GCC 12+ false-positives on StringZilla's intentional wide reads (u32/u64/ vector loads near
# a buffer end) when an ISA kernel is inlined into a string-literal-sized caller. Keep it a visible warning, not a
# build-breaking error.
set(stringzilla_gnu_warnings_
    "-Wall;-Wextra;-Wundef;-Wfatal-errors;-Wno-unknown-pragmas;-Wno-cast-function-type;-Wno-unused-function;-Wno-sign-conversion;-Wno-error=array-bounds"
)
set(stringzilla_clang_warnings_
    "-Wall;-Wextra;-Wundef;-Wfatal-errors;-Wno-unknown-pragmas;-Wno-sign-conversion;-Wdocumentation;-Wno-unused-function"
)
set(stringzilla_msvc_warnings_
    "/Bt" # Display build timings
    "/wd4068" # Disable warning: unknown pragma
    "/wd5030" # Disable warning: attribute is not recognized
    "/wd5051" # Disable warning: attribute requires a newer standard (e.g. [[maybe_unused]] in C++11/14)
    "/wd4146" # Disable warning: unary minus operator applied to unsigned type
    "/wd4996" # Disable warning: 'unsafe' functions like getenv, fopen (use _s variants)
    "/wd4244" # Disable warning: conversion with possible loss of data (e.g., float to int)
    "/wd4267" # Disable warning: conversion from 'size_t' to smaller type, possible loss of data
    # The conformance switches MSVC leaves off by default, which every other supported compiler behaves as.
    "/Zc:preprocessor"
    "/utf-8"
    "/bigobj"
    "$<$<COMPILE_LANGUAGE:CXX>:/permissive-;/Zc:__cplusplus>"
)
# NVCC forwards the host flags to the C++ compiler it drives.
if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    set(stringzilla_nvcc_warnings_
        "-Xcompiler=/Zc:preprocessor;-Xcompiler=/Zc:__cplusplus;-Xcompiler=/W3;-Xcompiler=/wd4068;-Xcompiler=/wd5030;-Xcompiler=/wd5051;-Xcompiler=/wd4146;-Xcompiler=/wd4996;-Xcompiler=/wd4244;-Xcompiler=/wd4267;-Xcompiler=/utf-8"
    )
    set(stringzilla_nvcc_werror_ "-Xcompiler=/WX")
else ()
    set(stringzilla_nvcc_warnings_
        "-Xcompiler=-Wfatal-errors;-Xcompiler=-Wall;-Xcompiler=-Wextra;-Xcompiler=-Wno-error=array-bounds;-Wno-unknown-pragmas;-Wno-cast-function-type;-Wno-unused-function"
    )
    set(stringzilla_nvcc_werror_ "")
endif ()
target_compile_options(
    stringzilla_warnings
    INTERFACE "$<${stringzilla_gnu_}:${stringzilla_gnu_warnings_}>"
              "$<${stringzilla_clang_}:${stringzilla_clang_warnings_}>"
              "$<${stringzilla_msvc_}:${stringzilla_msvc_warnings_}>"
              "$<${stringzilla_nvcc_}:${stringzilla_nvcc_warnings_}>"
)
if (STRINGZILLA_WERROR)
    target_compile_options(
        stringzilla_warnings INTERFACE "$<${stringzilla_gcc_style_}:-Werror>" "$<${stringzilla_msvc_}:/WX>"
                                       "$<${stringzilla_nvcc_}:${stringzilla_nvcc_werror_}>"
    )
endif ()

# Optimization, debug-info, and runtime-check flags. Everything keys on `$<CONFIG:...>` generator
# expressions rather than `CMAKE_BUILD_TYPE`, which is empty under multi-config generators like Visual
# Studio - string comparisons there would silently strip every optimization and debug flag.
function (stringzilla_set_optimization_flags target_ target_type_)
    # The runtime checks need the CRT, which the shared library leaves out; CMakeLists.txt strips CMake's own `/RTC1`.
    if (NOT target_type_ STREQUAL "SHARED_LIBRARY")
        target_compile_options(${target_} PRIVATE "$<$<AND:${stringzilla_msvc_},$<CONFIG:Debug>>:/RTC1>")
    endif ()
    # Release keeps a program database too, which CMake only gives Debug and RelWithDebInfo.
    target_compile_options(${target_} PRIVATE "$<$<AND:${stringzilla_msvc_},$<CONFIG:Release>>:/Zi>")

    if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        set(nvcc_debug_
            "-G" # Device debug symbols
            "-no-compress" # No compression of debug info
            "-Xcompiler=/Zi" # Host debugging symbols
            "-Xcompiler=/Oy-" # Frame pointers for stack traces
            "-Xcompiler=/Ob0" # Prevent host inlining
            "-maxrregcount=0" # No register count limits
        )
        set(nvcc_lineinfo_
            "-lineinfo" # Source correlation through optimized device code
            "-Xcompiler=/Zi" # Host debugging symbols
            "-Xcompiler=/Oy-" # Frame pointers for stack traces
        )
        set(nvcc_release_
            "-O2" # NVCC optimizations
            "-Xptxas=-O2" # PTX assembler optimizations
            "-Xcompiler=/O2" # Host optimizations
        )
    else ()
        set(nvcc_debug_
            "-G" # Device debug symbols
            "-no-compress" # No compression of debug info
            "-Xcompiler=-g" # Host debugging symbols explicitly
            "-Xcompiler=-fno-omit-frame-pointer" # Stack trace clarity
            "-Xcompiler=-fno-inline" # Prevent host inlining
            "-maxrregcount=0" # No register count limits
        )
        set(nvcc_lineinfo_
            "-lineinfo" # Source correlation through optimized device code
            "-Xcompiler=-g" # Host debugging symbols explicitly
            "-Xcompiler=-fno-omit-frame-pointer" # Stack trace clarity
        )
        set(nvcc_release_
            "-O2" # NVCC optimizations
            "-Xptxas=-O2" # PTX assembler optimizations
            "-Xcompiler=-O2" # Host optimizations
        )
    endif ()
    # `RelWithDebInfo` matched both lists and asked `ptxas` for `-G` beside `-O2`, which it refuses.
    # `-G` stays with `Debug`; `-lineinfo` carries the same source correlation through optimized code.
    # `Check`, `Profile` and `Develop` stand in for `RelWithDebInfo` in the presets that name them, here and in parents.
    target_compile_options(
        ${target_}
        PRIVATE
            "$<$<AND:${stringzilla_nvcc_},$<CONFIG:Debug>>:${nvcc_debug_}>"
            "$<$<AND:${stringzilla_nvcc_},$<CONFIG:RelWithDebInfo,Check,Profile,Develop,Trace,Sanitize>>:${nvcc_lineinfo_}>"
            "$<$<AND:${stringzilla_nvcc_},$<CONFIG:Release,RelWithDebInfo,Check,Profile,Develop,Trace,Sanitize>>:${nvcc_release_}>"
    )
endfunction ()

# Function to set the default compiler-specific flags
function (stringzilla_set_compiler_flags target_ cpp_standard_)
    get_target_property(target_type_ ${target_} TYPE)

    # The `$<0:>` keeps multi-configuration generators from adding a per-configuration subdirectory.
    set_target_properties(
        ${target_} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/$<0:> ARCHIVE_OUTPUT_DIRECTORY
                                                                                 ${CMAKE_BINARY_DIR}/$<0:>
    )

    # CMake spells the standard for every compiler, MSVC's `/std:c++latest` for 23 included.
    if (NOT cpp_standard_ STREQUAL "")
        set_target_properties(${target_} PROPERTIES CXX_STANDARD ${cpp_standard_} CUDA_STANDARD ${cpp_standard_})
    endif ()

    # Make sure CUDA C++ allows calling `constexpr` from device code
    target_compile_options(${target_} PRIVATE "$<${stringzilla_nvcc_}:--expt-relaxed-constexpr>")

    target_link_libraries(${target_} PRIVATE $<BUILD_INTERFACE:stringzilla_warnings>)
    stringzilla_set_optimization_flags(${target_} "${target_type_}")

    # Avoid builtin functions where we know what we are doing.
    if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        set(nvcc_builtins_ "-Xcompiler=/Oi-")
    else ()
        set(nvcc_builtins_ "-Xcompiler=-fno-builtin-memcmp" "-Xcompiler=-fno-builtin-memchr"
                           "-Xcompiler=-fno-builtin-memcpy" "-Xcompiler=-fno-builtin-memset"
        )
    endif ()
    target_compile_options(
        ${target_}
        PRIVATE
            "$<${stringzilla_msvc_}:/Oi->"
            "$<${stringzilla_nvcc_}:${nvcc_builtins_}>"
            "$<${stringzilla_gcc_style_}:-fno-builtin-memcmp;-fno-builtin-memchr;-fno-builtin-memcpy;-fno-builtin-memset>"
    )

    # On macOS, when using non-AppleClang compilers (e.g., Homebrew LLVM), explicitly link against libc++. AppleClang
    # automatically links the system libc++, but Homebrew LLVM requires explicit configuration. Only the C++ executables
    # link it: the libraries are C, and an archive would hand `c++abi` to its consumers without the path to find it.
    if (CMAKE_SYSTEM_NAME MATCHES "Darwin"
        AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
        AND target_type_ STREQUAL "EXECUTABLE"
    )
        target_compile_options(${target_} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-stdlib=libc++>")
        target_link_options(${target_} PRIVATE "$<$<LINK_LANGUAGE:CXX>:-stdlib=libc++>")
        # Find and link the C++ standard library from the compiler's installation Homebrew LLVM stores libc++ in
        # lib/c++ subdirectory
        get_filename_component(compiler_directory_ ${CMAKE_CXX_COMPILER} DIRECTORY)
        get_filename_component(compiler_root_ ${compiler_directory_} DIRECTORY)
        if (EXISTS "${compiler_root_}/lib/c++/libc++.dylib")
            target_link_options(${target_} PRIVATE "$<$<LINK_LANGUAGE:CXX>:-L${compiler_root_}/lib/c++>")
            target_link_libraries(${target_} PRIVATE "$<$<LINK_LANGUAGE:CXX>:c++abi>")
        elseif (EXISTS "${compiler_root_}/lib/libc++.dylib")
            target_link_options(${target_} PRIVATE "$<$<LINK_LANGUAGE:CXX>:-L${compiler_root_}/lib>")
        endif ()
    endif ()

    # Define STRINGZILLA_ARCH_BIG_ENDIAN_ macro based on system byte order
    target_compile_definitions(
        ${target_} PRIVATE "STRINGZILLA_ARCH_BIG_ENDIAN_=$<STREQUAL:${CMAKE_C_BYTE_ORDER},BIG_ENDIAN>"
    )

    # Sanitizers, which NVCC can't handle:
    # https://stackoverflow.com/questions/75590579/cuda-fails-to-initialise-when-address-sanitizer-is-enabled
    target_compile_definitions(${target_} PRIVATE "$<IF:$<CONFIG:Debug>,STRINGZILLA_DEBUG=1,STRINGZILLA_DEBUG=0>")
    if (STRINGZILLA_BUILD_SANITIZERS STREQUAL "address" AND NOT target_type_ STREQUAL "SHARED_LIBRARY")
        target_compile_options(
            ${target_}
            PRIVATE
                "$<${stringzilla_msvc_}:/fsanitize=address;/fsanitize=leak>"
                "$<${stringzilla_gcc_style_}:-fsanitize=address;-fsanitize=undefined>"
                # GCC misplaces the ASan frame of functions taking an SVE local's address
                "$<$<AND:$<C_COMPILER_ID:GNU>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},aarch64>>:-fno-stack-protector;-fno-sanitize-address-use-after-scope>"
        )
        target_link_options(
            ${target_} PRIVATE "$<${stringzilla_msvc_link_}:/fsanitize=address;/fsanitize=leak>"
            "$<${stringzilla_gcc_style_link_}:-fsanitize=address;-fsanitize=undefined>"
        )
    elseif (STRINGZILLA_BUILD_SANITIZERS STREQUAL "thread" AND NOT target_type_ STREQUAL "SHARED_LIBRARY")
        target_compile_options(${target_} PRIVATE "$<${stringzilla_gcc_style_}:-fsanitize=thread>")
        target_link_options(${target_} PRIVATE "$<${stringzilla_gcc_style_link_}:-fsanitize=thread>")
    endif ()

    if (STRINGZILLA_BUILD_COVERAGE)
        target_compile_options(
            ${target_} PRIVATE "$<${stringzilla_clang_}:-fprofile-instr-generate;-fcoverage-mapping>"
        )
        target_link_options(
            ${target_} PRIVATE "$<${stringzilla_clang_link_}:-fprofile-instr-generate;-fcoverage-mapping>"
        )
    endif ()
endfunction ()

# The C++ API throws through Wasm exceptions, and the suites need WASI's emulated libc; a parent picks its own.
if (CMAKE_SYSTEM_NAME STREQUAL "WASI" AND PROJECT_IS_TOP_LEVEL)
    add_compile_definitions(_WASI_EMULATED_SIGNAL _WASI_EMULATED_MMAN _WASI_EMULATED_PROCESS_CLOCKS)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fwasm-exceptions;SHELL:-mllvm -wasm-use-legacy-eh=false>")
    add_link_options(
        -fwasm-exceptions -lunwind -lwasi-emulated-signal -lwasi-emulated-mman -lwasi-emulated-process-clocks
    )
endif ()

# Release builds name no build paths, in fetched dependencies too, and NVCC hands the map to its host compiler.
set(stringzilla_path_map_ "$<IF:$<CXX_COMPILER_ID:MSVC>,/pathmap:,-ffile-prefix-map=>${PROJECT_SOURCE_DIR}=.")
add_compile_options(
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:C,CXX>:${stringzilla_path_map_}>>"
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${stringzilla_path_map_}>>"
)

# The build type of the `check` preset, which fetched dependencies take too.
set(CMAKE_C_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
set(CMAKE_CXX_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
if (MSVC AND CMAKE_BUILD_TYPE STREQUAL "Check")
    message(FATAL_ERROR "MSVC rejects the Clang levels of the Check build type; name Debug, Release, RelWithDebInfo "
                        "or MinSizeRel"
    )
endif ()
