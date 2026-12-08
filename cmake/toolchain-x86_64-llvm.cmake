# x86-64 Linux with glibc, compiled by Clang and LLD against Debian-layout cross headers, run under QEMU.
#
# ~~~
#   sudo apt install clang lld crossbuild-essential-amd64 qemu-user
#   CC=clang CXX=clang++ cmake --preset linux_x86_64
#   cmake --build --preset linux_x86_64
#   ctest --preset linux_x86_64
# ~~~
#
# For a Linux host of another architecture. `-D X86_QEMU_CPU=...` picks the emulated CPU: `max`, the default, has every
# extension QEMU knows, while `Haswell-noTSX-IBRS` runs that tier alone. QEMU's TCG has no AVX-512, so those tiers need
# Intel SDE on an x86 host. `-D CMAKE_SYSROOT=...` builds against another target root, which QEMU then loads libraries
# from unless `QEMU_LD_PREFIX` names one.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
set(CMAKE_C_COMPILER_TARGET x86_64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET x86_64-linux-gnu)
set(CMAKE_ASM_COMPILER_TARGET x86_64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# The `ONLY` modes confine nothing without a root, which would leave the host's own libraries and headers in reach.
if (CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
else ()
    set(CMAKE_FIND_ROOT_PATH /usr/x86_64-linux-gnu)
endif ()
# A foreign host's GNU linker reads no LLVM bitcode for another architecture, which link-time optimization leaves.
set(CMAKE_LINKER_TYPE LLD)
# QEMU's loader prefix follows CMAKE_SYSROOT, but not the host's `/` that holds no target loader, else Debian's layout.
if (DEFINED ENV{QEMU_LD_PREFIX})
    set(cross_loader_ "$ENV{QEMU_LD_PREFIX}")
elseif (CMAKE_SYSROOT AND NOT CMAKE_SYSROOT STREQUAL "/")
    set(cross_loader_ "${CMAKE_SYSROOT}")
else ()
    set(cross_loader_ "/usr/x86_64-linux-gnu")
endif ()
set(X86_QEMU_CPU
    "max"
    CACHE STRING "The CPU `qemu-x86_64` emulates"
)
find_program(cross_runner_ qemu-x86_64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${X86_QEMU_CPU}")
endif ()
