/**
 *  @file probes/neon.c
 *  @author Ash Vardanian
 *  @date July 9, 2026
 *  @brief Whether the toolchain builds the NEON kernels, the AArch64 baseline SIMD kit.
 */
#define STRINGZILLA_HEADER_ONLY 1
#define STRINGZILLA_ARCH_ARM64_NEON_ 1
#include "stringzilla/find.h" // `sz_find_byte_neon`; the hub, whose header-only tail defines the tier

int main(void) {
    char haystack[64] = {'x'};
    sz_cptr_t match = 0;
    sz_find_byte_neon(haystack, sizeof(haystack), "x", &match, 0);
    return match != haystack;
}
