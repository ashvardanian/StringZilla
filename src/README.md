# StringZilla C Libraries

This part of the project builds the compiled library behind the `_best` dispatch points that `c/stringzilla/` declares, from the kernels in `include/stringzilla/`.

- `stringzilla.c` holds the cross-family exports: versions, statuses, capability queries and `sz_find_kernel_punned`.
- `capabilities/<capability>.c` defines that capability's kernels, once for the whole library, by including its tier headers.
- `dispatch/<family>.c` holds each family's capability lists, its `_best` dispatch points and its finder, sharing the kernel pick in `dispatch.h`.
- `capabilities/cuda.cu`, `capabilities/rocm.hip` and `capabilities/metal.c` define the engines' `cuda`, `rocm` and `metal` kernels and each vendor's device exports, joining the same library under `STRINGZILLA_CUDA_ARCH`, `STRINGZILLA_ROCM_ARCH` and `STRINGZILLA_METAL_ARCH`.
- `missing/cuda.c`, `missing/rocm.c` and `missing/metal.c` take a vendor's place when its switch is empty, exporting the same device queries and allocator twins, each answering `sz_missing_gpu_k` but the `void` stream frees.
- `parallel.h` and `parallel.c` run independent tiles on each platform's own thread pool, and are compiled into the Python and Node extensions, never into the libraries.

Which `STRINGZILLA_TARGET_*` capabilities a build enables is decided by the top-level `probes/` programs, which CMake compiles for every binding: each capability's probe, `probes/<capability>.c`, calls one of its kernels, compiled header-only at the baseline flags as the library compiles it, to learn whether the toolchain builds them.
Every unit compiles at the architecture's floor, and each capability's tier headers scope its kernels with a target pragma, so the library carries every capability the toolchain builds and dispatches by runtime detection.
LASX and POWER9 scope per function only under GCC 15 or newer, as Clang's `lasxintrin.h` and `altivec.h` stay closed without `-mlasx` and `-mcpu=power9`.
`-D STRINGZILLA_TARGET_<CAPABILITY>=0` drops a capability, and `=1` keeps one only where its probe compiles.
