# RISC-V 64 Linux with glibc, compiled by Clang against Debian-layout cross headers, run under QEMU.
#
# ~~~
#   sudo apt install clang lld gcc-riscv64-linux-gnu g++-riscv64-linux-gnu libc6-dev-riscv64-cross qemu-user
#   CC=clang CXX=clang++ cmake --preset linux_riscv64
#   cmake --build --preset linux_riscv64
#   ctest --preset linux_riscv64
# ~~~
#
# `-D RISCV_QEMU_CPU=...` picks the emulated CPU: the preset's `max,zicbom=false` has every extension QEMU knows but
# Zicbom, so the tests exercise every kit, while `rv64` runs the floor alone. `-D CMAKE_SYSROOT=...` builds against
# another target root, which QEMU then loads libraries from unless `QEMU_LD_PREFIX` names one.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
set(CMAKE_C_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_ASM_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# The `ONLY` modes confine nothing without a root, which would leave the host's own libraries and headers in reach.
if (CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
else ()
    set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
endif ()
# A foreign host's GNU linker reads no LLVM bitcode for another architecture, which link-time optimization leaves.
set(CMAKE_LINKER_TYPE LLD)
# QEMU's loader prefix follows CMAKE_SYSROOT, but not the host's `/` that holds no target loader, else Debian's layout.
if (DEFINED ENV{QEMU_LD_PREFIX})
    set(cross_loader_ "$ENV{QEMU_LD_PREFIX}")
elseif (CMAKE_SYSROOT AND NOT CMAKE_SYSROOT STREQUAL "/")
    set(cross_loader_ "${CMAKE_SYSROOT}")
else ()
    set(cross_loader_ "/usr/riscv64-linux-gnu")
endif ()
# QEMU's user mode reports Zicbom yet traps `cbo.clean`, so the default core leaves it out.
set(RISCV_QEMU_CPU
    "rva23s64,zacas=true,vlen=256,zicbom=false"
    CACHE STRING "The CPU `qemu-riscv64` emulates"
)
find_program(cross_runner_ qemu-riscv64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${RISCV_QEMU_CPU}")
endif ()
