# LoongArch 64 Linux, cross-compiled with GCC 15 or newer, and run under QEMU.
#
# ~~~
#   sudo apt install g++-15-loongarch64-linux-gnu qemu-user
#   cmake -B build_loongarch64_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-loongarch64-gnu.cmake
#   cmake --build build_loongarch64_gnu
# ~~~
#
# Inputs, also read from the environment so try-compiles and `check_ipo_supported()` see them:
#   -D LOONGARCH_TOOLCHAIN_PATH=/opt/loongarch a self-contained toolchain with its own rootfs
#   -D LOONGARCH_TRIPLE=loongarch64-linux-gnu  the compiler prefix and multiarch directory
#   -D LOONGARCH_COMPILER_SUFFIX=-15           the default, picking `<triple>-gcc-15`
#   -D LOONGARCH_SYSROOT=...                   that rootfs, by default `<toolchain>/sysroot`
#   -D LOONGARCH_QEMU_LD_PREFIX=...            guest libraries, `/usr/<triple>` or the sysroot
#   -D LOONGARCH_QEMU_CPU=la464                the emulated CPU
#
# GCC 15 is the floor: its `#pragma GCC target("lasx")` is the first to open `lasxintrin.h` inside
# a kernel's region, so the suffix defaults to `-15`. QEMU emulates `la464` by default, which runs
# LSX and LASX; `-D LOONGARCH_QEMU_CPU=la464,lsx=off,lasx=off` runs the floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR loongarch64)

set(cross_inputs_ LOONGARCH_TOOLCHAIN_PATH LOONGARCH_TRIPLE LOONGARCH_COMPILER_SUFFIX LOONGARCH_SYSROOT
                  LOONGARCH_QEMU_LD_PREFIX LOONGARCH_QEMU_CPU
)
foreach (input_ IN LISTS cross_inputs_)
    if (NOT DEFINED ${input_} AND NOT "$ENV{${input_}}" STREQUAL "")
        set(${input_} "$ENV{${input_}}")
    endif ()
endforeach ()
if (NOT DEFINED LOONGARCH_TRIPLE)
    set(LOONGARCH_TRIPLE loongarch64-linux-gnu)
endif ()
if (NOT DEFINED LOONGARCH_COMPILER_SUFFIX)
    set(LOONGARCH_COMPILER_SUFFIX -15)
endif ()
if (NOT DEFINED LOONGARCH_SYSROOT AND DEFINED LOONGARCH_TOOLCHAIN_PATH)
    set(LOONGARCH_SYSROOT "${LOONGARCH_TOOLCHAIN_PATH}/sysroot")
endif ()
if (NOT DEFINED LOONGARCH_QEMU_LD_PREFIX AND DEFINED ENV{QEMU_LD_PREFIX})
    set(LOONGARCH_QEMU_LD_PREFIX "$ENV{QEMU_LD_PREFIX}")
elseif (NOT DEFINED LOONGARCH_QEMU_LD_PREFIX AND DEFINED LOONGARCH_SYSROOT)
    set(LOONGARCH_QEMU_LD_PREFIX "${LOONGARCH_SYSROOT}")
elseif (NOT DEFINED LOONGARCH_QEMU_LD_PREFIX)
    set(LOONGARCH_QEMU_LD_PREFIX "/usr/${LOONGARCH_TRIPLE}")
endif ()
if (NOT DEFINED LOONGARCH_QEMU_CPU)
    set(LOONGARCH_QEMU_CPU la464)
endif ()
set(ENV{LOONGARCH_TOOLCHAIN_PATH} "${LOONGARCH_TOOLCHAIN_PATH}")
set(ENV{LOONGARCH_TRIPLE} "${LOONGARCH_TRIPLE}")
set(ENV{LOONGARCH_COMPILER_SUFFIX} "${LOONGARCH_COMPILER_SUFFIX}")
set(ENV{LOONGARCH_SYSROOT} "${LOONGARCH_SYSROOT}")
set(ENV{LOONGARCH_QEMU_LD_PREFIX} "${LOONGARCH_QEMU_LD_PREFIX}")
set(ENV{LOONGARCH_QEMU_CPU} "${LOONGARCH_QEMU_CPU}")
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ${cross_inputs_})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if (DEFINED LOONGARCH_TOOLCHAIN_PATH)
    set(cross_prefix_ "${LOONGARCH_TOOLCHAIN_PATH}/bin/${LOONGARCH_TRIPLE}-")
else ()
    set(cross_prefix_ "${LOONGARCH_TRIPLE}-")
endif ()
set(CMAKE_C_COMPILER "${cross_prefix_}gcc${LOONGARCH_COMPILER_SUFFIX}")
set(CMAKE_CXX_COMPILER "${cross_prefix_}g++${LOONGARCH_COMPILER_SUFFIX}")
if (DEFINED LOONGARCH_SYSROOT)
    set(CMAKE_SYSROOT "${LOONGARCH_SYSROOT}")
    set(CMAKE_FIND_ROOT_PATH "${LOONGARCH_SYSROOT}")
endif ()

find_program(cross_qemu_ qemu-loongarch64)
if (cross_qemu_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_qemu_};-L;${LOONGARCH_QEMU_LD_PREFIX};-cpu;${LOONGARCH_QEMU_CPU}")
endif ()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
