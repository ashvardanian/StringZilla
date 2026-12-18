/**
 *  @file probes/icelake.c
 *  @author Ash Vardanian
 *  @date July 9, 2026
 *  @brief Whether the toolchain builds the Ice Lake kernels, x86-64 AVX-512 with VBMI, VNNI, VAES.
 */
#define STRINGZILLA_HEADER_ONLY 1
#define STRINGZILLA_ARCH_X8664_ICELAKE_ 1
#include "stringzilla/hash.h" // `sz_hash_icelake`; the hub, whose header-only tail defines the tier

int main(void) {
    // Past 64 bytes the kernel takes its 512-bit VAES loop; shorter ones stay in 128-bit registers.
    char text[128] = {'x'};
    sz_u64_t hash = 0;
    sz_hash_icelake(text, sizeof(text), 42, &hash, 0);
    return hash == 0;
}
