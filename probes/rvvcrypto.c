/**
 *  @file probes/rvvcrypto.c
 *  @author Ash Vardanian
 *  @date July 9, 2026
 *  @brief Whether the toolchain builds the RVV Crypto kernels: Zvkned, Zvknhb and Zvkg.
 */
#define STRINGZILLA_HEADER_ONLY 1
#define STRINGZILLA_ARCH_RISCV64_RVVCRYPTO_ 1
#include "stringzilla/hash.h"   // `sz_hash_rvvcrypto`; the hub, whose header-only tail defines the tier
#include "stringzilla/cipher.h" // `sz_aes256_gcm_key_init_rvvcrypto`; the hub, whose header-only tail defines the tier

int main(void) {
    char text[64] = {'x'};
    sz_u64_t hash = 0;
    sz_hash_rvvcrypto(text, sizeof(text), 42, &hash, 0);
    sz_u8_t const secret[32] = {'x'};
    sz_aes256_gcm_key_t key;
    sz_aes256_gcm_key_init_rvvcrypto(&key, secret, 0);
    return hash == 0;
}
