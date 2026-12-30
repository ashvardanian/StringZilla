# Hash: Byte Sum, AES Hash, and SHA-256

This directory holds the digest kernels behind `sz_bytesum_best`, `sz_hash_best`, the multi-seed `sz_hash_multiseed_best` fan-out, the streaming `sz_sha256_state_init_best` / `sz_sha256_state_update_best` / `sz_sha256_state_digest_best` trio, the batched `sz_sha256_multistate_update_best` / `sz_sha256_multistate_digest_best` pair, and the column hash `sz_hash_strings_best`, which hashes every string of a collection under one seed in one call.
Each operation has a serial baseline plus per-ISA SIMD backends — `westmere`, `haswell`, `skylake`, `icelake` on x86, with a dedicated `goldmont` SHA-NI path for SHA-256.
SHA-256 has no Ice Lake form: SHA-NI is 128-bit only and has no VEX or EVEX encoding, so `goldmont` is the widest single-message kernel there will be.

On Power, `powervsx` compresses with POWER8's `vshasigmaw`, which computes the SHA-256 sigma functions of every lane but no round, so each working variable sits splatted across its own register.
Each `_best` dispatch point runs the best kernel among the capabilities its caller passes.

## Multi-state SHA-256

Hashing one message is a serial dependency chain: every block feeds the next, so no amount of vector width makes a single digest faster, which is why the single-message column tops out at whatever the SHA-NI instructions deliver.
Independent messages have no such dependency between them.
`sz_sha256_multistate_update_best` takes one message per lane and runs the ordinary SHA-256 arithmetic across sixteen of them at once on AVX-512, or eight on AVX2, holding the state word-major so each vector register carries the same hash word from every lane.
On CUDA, ROCm and Metal every message gets its own thread, so a batch of millions of messages, kept as one tape in device memory, fills the GPU.
The CUDA rows hash the whole corpus per call, digests included, where the CPU rows hash sixteen messages per call.

Lanes are grouped by vector width, and a group advances one block per turn until its longest member is done.
Shorter lanes retire as they finish and are simply left out of the remaining turns, so a batch of ragged lengths is correct and stays vectorized throughout — but a group still costs as much as its longest message, and a lane that retires early leaves its slot idle.
Throughput therefore depends on how evenly lengths are distributed inside a group, which is entirely the caller's to arrange: feeding messages in length order puts similar lengths together and keeps groups full.
`sz_sort_order_best` produces that ordering.

The two ends of that behaviour are visible in the benchmark, which carries `_one_short` and `_one_long` variants of every multi-state row: trimming one lane of sixteen barely moves the numbers, while stretching one lane to eight times its neighbours drags every backend down to roughly the serial rate, batched or not.

Message length decides how much the width is worth, because each call exchanges the lane states into word-major registers and back again afterwards, and that cost is fixed per call rather than per block.
At line length the sixteen-wide kernel is about half again as fast as the single-message SHA-NI path; by several kilobytes per lane it is more than twice as fast.

## Methodology

Cells are dual: throughput in GB/s and hash rate in millions of hashes per second, measured with `bench/token.cpp` over the `leipzig1M.txt` corpus, reporting the median of repeated runs.
The Standard row is the platform's best stock equivalent per column — `std::accumulate` for Byte Sum and `std::hash` for the hashing columns.
Token length matters, so results are split into a Short Words table (tokens averaging 5 bytes) and a Long Lines table (tokens averaging 130 bytes).
Multi-seed hashing emits eight digests per input, so its hash rate is far higher at comparable throughput; SHA-256's accelerator is the SHA-NI path, shown as the Goldmont row.
Each multi-state row pairs its own tier's update with its own tier's digest, which matters more than it sounds: Goldmont is legacy-SSE SHA-NI while Skylake and above are AVX-512, and letting every row borrow one shared wide digest both lends the narrow tiers a kernel they do not have and makes the SHA-NI ones pay an AVX-SSE transition on every instruction.
A `↑` cell means there is no dedicated kernel at that ISA level, so the dispatcher reuses whichever tier does supply one — usually the tier above, but SHA-256 on Ice Lake reaches back down to Goldmont.
An empty cell is genuinely-missing data.

## Short Words

| Backend                   |                Byte Sum |                    Hash |         Multi-seed Hash |                SHA-256 |     Multi-state SHA-256 |
| :------------------------ | ----------------------: | ----------------------: | ----------------------: | ---------------------: | ----------------------: |
| Standard @ 1× Intel Xeon6 |  0.30 GB/s · 64 Mhash/s |  0.28 GB/s · 59 Mhash/s |                       … |                      … |                       … |
| Serial @ 1× Intel Xeon6   |  0.31 GB/s · 64 Mhash/s |  0.06 GB/s · 13 Mhash/s |  0.08 GB/s · 16 Mhash/s |  0.02 GB/s · 4 Mhash/s |   0.02 GB/s · 4 Mhash/s |
| Westmere @ 1× Intel Xeon6 |                       ↑ |  0.29 GB/s · 61 Mhash/s | 1.24 GB/s · 260 Mhash/s |                      ↑ |                       ↑ |
| Goldmont @ 1× Intel Xeon6 |                       ↑ |                       ↑ |                       ↑ | 0.06 GB/s · 13 Mhash/s |  0.06 GB/s · 13 Mhash/s |
| Haswell @ 1× Intel Xeon6  |  0.28 GB/s · 60 Mhash/s |                       ↑ |                       ↑ |                      ↑ |   0.04 GB/s · 9 Mhash/s |
| Skylake @ 1× Intel Xeon6  | 1.98 GB/s · 415 Mhash/s | 1.72 GB/s · 361 Mhash/s |                       ↑ |                      ↑ |  0.13 GB/s · 26 Mhash/s |
| Ice Lake @ 1× Intel Xeon6 | 2.02 GB/s · 424 Mhash/s | 1.62 GB/s · 341 Mhash/s | 3.37 GB/s · 707 Mhash/s |                      ↑ |                       ↑ |
| NEON @ 1× AWS Graviton4   |                       … |                       … |                       … |                      … |                       … |
| SVE @ 1× AWS Graviton3    |                       … |                       … |                       … |                      … |                       … |
| Power VSX @ 1× IBM POWER9 |                       … |                       … |                       … |                      … |                       … |
| CUDA @ 18× Nvidia SM103   |                       … |                       … |                       … |                      … | 2.36 GB/s · 496 Mhash/s |

## Long Lines

| Backend                   |                Byte Sum |                   Hash |          Multi-seed Hash |               SHA-256 |      Multi-state SHA-256 |
| :------------------------ | ----------------------: | ---------------------: | -----------------------: | --------------------: | -----------------------: |
| Standard @ 1× Intel Xeon6 |  4.49 GB/s · 37 Mhash/s | 4.10 GB/s · 34 Mhash/s |                        … |                     … |                        … |
| Serial @ 1× Intel Xeon6   |  2.38 GB/s · 20 Mhash/s |  0.31 GB/s · 3 Mhash/s |    0.32 GB/s · 3 Mhash/s | 0.18 GB/s · 2 Mhash/s |    0.18 GB/s · 2 Mhash/s |
| Westmere @ 1× Intel Xeon6 |                       ↑ | 3.16 GB/s · 26 Mhash/s |   3.66 GB/s · 31 Mhash/s |                     ↑ |                        ↑ |
| Goldmont @ 1× Intel Xeon6 |                       ↑ |                      ↑ |                        ↑ | 0.81 GB/s · 7 Mhash/s |    0.85 GB/s · 7 Mhash/s |
| Haswell @ 1× Intel Xeon6  |  3.96 GB/s · 33 Mhash/s |                      ↑ |                        ↑ |                     ↑ |    0.38 GB/s · 3 Mhash/s |
| Skylake @ 1× Intel Xeon6  | 10.29 GB/s · 86 Mhash/s | 3.20 GB/s · 27 Mhash/s |                        ↑ |                     ↑ |    0.99 GB/s · 8 Mhash/s |
| Ice Lake @ 1× Intel Xeon6 |  8.72 GB/s · 73 Mhash/s | 8.16 GB/s · 68 Mhash/s | 16.16 GB/s · 135 Mhash/s |                     ↑ |                        ↑ |
| NEON @ 1× AWS Graviton4   |                       … |                      … |                        … |                     … |                        … |
| SVE @ 1× AWS Graviton3    |                       … |                      … |                        … |                     … |                        … |
| Power VSX @ 1× IBM POWER9 |                       … |                      … |                        … |                     … |                        … |
| CUDA @ 18× Nvidia SM103   |                       … |                      … |                        … |                     … | 17.87 GB/s · 149 Mhash/s |

## Columns

`sz_hash_strings_best` hashes a batch of English lines under one seed per call.

| Backend                    |         `hash_strings` |
| :------------------------- | ---------------------: |
| Serial @ 1× Intel Xeon6    |                      … |
| Ice Lake @ 1× Intel Xeon6  |                      … |
| Serial @ 1× Apple M5 Pro   |  0.59 GB/s · 5 Mhash/s |
| NEON AES @ 1× Apple M5 Pro | 6.21 GB/s · 48 Mhash/s |
