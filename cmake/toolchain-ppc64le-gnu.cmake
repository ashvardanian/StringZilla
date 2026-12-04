# POWER little-endian Linux, cross-compiled with GCC 15 or newer, and run under QEMU.
#
# ~~~
#   sudo apt install g++-15-powerpc64le-linux-gnu qemu-user
#   cmake -B build_ppc64le_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-ppc64le-gnu.cmake
#   cmake --build build_ppc64le_gnu
# ~~~
#
# Inputs, also read from the environment so try-compiles and `check_ipo_supported()` see them:
#   -D PPC_TOOLCHAIN_PATH=/opt/ppc      a self-contained toolchain with its own rootfs
#   -D PPC_TRIPLE=powerpc64le-linux-gnu the compiler prefix and multiarch directory
#   -D PPC_COMPILER_SUFFIX=-15          the default, picking `<triple>-gcc-15`
#   -D PPC_SYSROOT=...                  that rootfs, by default `<toolchain>/sysroot`
#   -D PPC_QEMU_LD_PREFIX=...           guest libraries, `/usr/<triple>` or the sysroot
#   -D PPC_QEMU_CPU=power10             the emulated CPU
#
# GCC 15 is the floor: its `#pragma GCC target("power9-vector")` is the first to open the POWER9
# half of `altivec.h` inside a kernel's region, so the suffix defaults to `-15`. QEMU emulates
# `power10` by default; `-D PPC_QEMU_CPU=power8` runs the floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR ppc64le)

set(cross_inputs_ PPC_TOOLCHAIN_PATH PPC_TRIPLE PPC_COMPILER_SUFFIX PPC_SYSROOT PPC_QEMU_LD_PREFIX PPC_QEMU_CPU)
foreach (input_ IN LISTS cross_inputs_)
    if (NOT DEFINED ${input_} AND NOT "$ENV{${input_}}" STREQUAL "")
        set(${input_} "$ENV{${input_}}")
    endif ()
endforeach ()
if (NOT DEFINED PPC_TRIPLE)
    set(PPC_TRIPLE powerpc64le-linux-gnu)
endif ()
if (NOT DEFINED PPC_COMPILER_SUFFIX)
    set(PPC_COMPILER_SUFFIX -15)
endif ()
if (NOT DEFINED PPC_SYSROOT AND DEFINED PPC_TOOLCHAIN_PATH)
    set(PPC_SYSROOT "${PPC_TOOLCHAIN_PATH}/sysroot")
endif ()
if (NOT DEFINED PPC_QEMU_LD_PREFIX AND DEFINED ENV{QEMU_LD_PREFIX})
    set(PPC_QEMU_LD_PREFIX "$ENV{QEMU_LD_PREFIX}")
elseif (NOT DEFINED PPC_QEMU_LD_PREFIX AND DEFINED PPC_SYSROOT)
    set(PPC_QEMU_LD_PREFIX "${PPC_SYSROOT}")
elseif (NOT DEFINED PPC_QEMU_LD_PREFIX)
    set(PPC_QEMU_LD_PREFIX "/usr/${PPC_TRIPLE}")
endif ()
if (NOT DEFINED PPC_QEMU_CPU)
    set(PPC_QEMU_CPU power10)
endif ()
set(ENV{PPC_TOOLCHAIN_PATH} "${PPC_TOOLCHAIN_PATH}")
set(ENV{PPC_TRIPLE} "${PPC_TRIPLE}")
set(ENV{PPC_COMPILER_SUFFIX} "${PPC_COMPILER_SUFFIX}")
set(ENV{PPC_SYSROOT} "${PPC_SYSROOT}")
set(ENV{PPC_QEMU_LD_PREFIX} "${PPC_QEMU_LD_PREFIX}")
set(ENV{PPC_QEMU_CPU} "${PPC_QEMU_CPU}")
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ${cross_inputs_})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if (DEFINED PPC_TOOLCHAIN_PATH)
    set(cross_prefix_ "${PPC_TOOLCHAIN_PATH}/bin/${PPC_TRIPLE}-")
else ()
    set(cross_prefix_ "${PPC_TRIPLE}-")
endif ()
set(CMAKE_C_COMPILER "${cross_prefix_}gcc${PPC_COMPILER_SUFFIX}")
set(CMAKE_CXX_COMPILER "${cross_prefix_}g++${PPC_COMPILER_SUFFIX}")
if (DEFINED PPC_SYSROOT)
    set(CMAKE_SYSROOT "${PPC_SYSROOT}")
    set(CMAKE_FIND_ROOT_PATH "${PPC_SYSROOT}")
endif ()

find_program(cross_qemu_ qemu-ppc64le)
if (cross_qemu_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_qemu_};-L;${PPC_QEMU_LD_PREFIX};-cpu;${PPC_QEMU_CPU}")
endif ()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
