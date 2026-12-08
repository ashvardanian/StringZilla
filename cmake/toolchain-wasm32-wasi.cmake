# WebAssembly 32-bit under WASI Preview 1, single-threaded, run under Wasmtime.
#
# ~~~
#   curl https://wasmtime.dev/install.sh -sSf | bash
#   export WASI_SDK_PATH=~/wasi-sdk # unpacked from github.com/WebAssembly/wasi-sdk/releases
#   cmake --preset wasm32_wasi
#   cmake --build --preset wasm32_wasi
#   ctest --preset wasm32_wasi
# ~~~
#
# Builds with a 1 MiB stack; `toolchain-wasm32-wasi-threads.cmake` is the threaded variant.
if (NOT DEFINED ENV{WASI_SDK_PATH})
    message(FATAL_ERROR "Set WASI_SDK_PATH to a WASI SDK installation")
endif ()
include("$ENV{WASI_SDK_PATH}/share/cmake/wasi-sdk-p1.cmake")
# The SDK's own file sets the `ONLY` find modes but no root, which leaves `find_*` searching the host.
set(CMAKE_FIND_ROOT_PATH "$ENV{WASI_SDK_PATH}/share/wasi-sysroot")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,-z,stack-size=1048576")
find_program(wasi_runner_ wasmtime)
if (wasi_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR
        "${wasi_runner_};run;-W;relaxed-simd=y,exceptions=y;-S;inherit-env=y;--dir;.;--dir;${CMAKE_BINARY_DIR}"
        CACHE STRING "Runs the WASI programs"
    )
endif ()
