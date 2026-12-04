# 32-bit Arm Linux, hard-float, cross-compiled with GCC, and run under QEMU.
#
# ~~~
#   sudo apt install g++-arm-linux-gnueabihf qemu-user
#   cmake -B build_armv7_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-armv7-gnu.cmake
#   cmake --build build_armv7_gnu
# ~~~
#
# Inputs, also read from the environment so try-compiles and `check_ipo_supported()` see them:
#   -D ARMV7_TOOLCHAIN_PATH=/opt/armv   a self-contained toolchain with its own rootfs
#   -D ARMV7_TRIPLE=arm-linux-gnueabihf the compiler prefix and multiarch directory
#   -D ARMV7_COMPILER_SUFFIX=-15        for versioned compilers like `<triple>-gcc-15`
#   -D ARMV7_SYSROOT=...                that rootfs, by default `<toolchain>/sysroot`
#   -D ARMV7_QEMU_LD_PREFIX=...         guest libraries, `/usr/<triple>` or the sysroot
#   -D ARMV7_QEMU_CPU=max               the emulated CPU
#
# The one 32-bit Linux target, so it is what catches a `size_t` assumed to be eight bytes.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR armv7)

set(cross_inputs_ ARMV7_TOOLCHAIN_PATH ARMV7_TRIPLE ARMV7_COMPILER_SUFFIX ARMV7_SYSROOT ARMV7_QEMU_LD_PREFIX
                  ARMV7_QEMU_CPU
)
foreach (input_ IN LISTS cross_inputs_)
    if (NOT DEFINED ${input_} AND NOT "$ENV{${input_}}" STREQUAL "")
        set(${input_} "$ENV{${input_}}")
    endif ()
endforeach ()
if (NOT DEFINED ARMV7_TRIPLE)
    set(ARMV7_TRIPLE arm-linux-gnueabihf)
endif ()
if (NOT DEFINED ARMV7_SYSROOT AND DEFINED ARMV7_TOOLCHAIN_PATH)
    set(ARMV7_SYSROOT "${ARMV7_TOOLCHAIN_PATH}/sysroot")
endif ()
if (NOT DEFINED ARMV7_QEMU_LD_PREFIX AND DEFINED ENV{QEMU_LD_PREFIX})
    set(ARMV7_QEMU_LD_PREFIX "$ENV{QEMU_LD_PREFIX}")
elseif (NOT DEFINED ARMV7_QEMU_LD_PREFIX AND DEFINED ARMV7_SYSROOT)
    set(ARMV7_QEMU_LD_PREFIX "${ARMV7_SYSROOT}")
elseif (NOT DEFINED ARMV7_QEMU_LD_PREFIX)
    set(ARMV7_QEMU_LD_PREFIX "/usr/${ARMV7_TRIPLE}")
endif ()
if (NOT DEFINED ARMV7_QEMU_CPU)
    set(ARMV7_QEMU_CPU max)
endif ()
set(ENV{ARMV7_TOOLCHAIN_PATH} "${ARMV7_TOOLCHAIN_PATH}")
set(ENV{ARMV7_TRIPLE} "${ARMV7_TRIPLE}")
set(ENV{ARMV7_COMPILER_SUFFIX} "${ARMV7_COMPILER_SUFFIX}")
set(ENV{ARMV7_SYSROOT} "${ARMV7_SYSROOT}")
set(ENV{ARMV7_QEMU_LD_PREFIX} "${ARMV7_QEMU_LD_PREFIX}")
set(ENV{ARMV7_QEMU_CPU} "${ARMV7_QEMU_CPU}")
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ${cross_inputs_})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if (DEFINED ARMV7_TOOLCHAIN_PATH)
    set(cross_prefix_ "${ARMV7_TOOLCHAIN_PATH}/bin/${ARMV7_TRIPLE}-")
else ()
    set(cross_prefix_ "${ARMV7_TRIPLE}-")
endif ()
set(CMAKE_C_COMPILER "${cross_prefix_}gcc${ARMV7_COMPILER_SUFFIX}")
set(CMAKE_CXX_COMPILER "${cross_prefix_}g++${ARMV7_COMPILER_SUFFIX}")
if (DEFINED ARMV7_SYSROOT)
    set(CMAKE_SYSROOT "${ARMV7_SYSROOT}")
    set(CMAKE_FIND_ROOT_PATH "${ARMV7_SYSROOT}")
endif ()

find_program(cross_qemu_ qemu-arm)
if (cross_qemu_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_qemu_};-L;${ARMV7_QEMU_LD_PREFIX};-cpu;${ARMV7_QEMU_CPU}")
endif ()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
