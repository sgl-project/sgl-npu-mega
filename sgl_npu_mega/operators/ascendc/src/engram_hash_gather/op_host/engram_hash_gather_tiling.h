// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_ENGRAM_HASH_GATHER_TILING_H
#define DSV41_ENGRAM_HASH_GATHER_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_input {

// DirectReduce UB_MEM window layout (must match comm/mte/layout.h with kBlocks=16, kBanks=2)
constexpr unsigned kWorld = 8u;
constexpr unsigned kLanes = 16u;
constexpr unsigned kSlotWords = 8u;                              // 32B DMA granule per writer
constexpr unsigned kTableWords = kWorld * kSlotWords;            // 64 uint32 = 256B per bank per lane
constexpr unsigned kFlagsWords = 2u * kLanes * kTableWords;      // 2048 uint32 = 8,192B
constexpr unsigned kSliceWords = (9u * 5120u) / kLanes;          // 2880 uint32 = 11,520B per lane per bank
constexpr unsigned kSliceBytes = kSliceWords * sizeof(uint32_t); // 11,520B
constexpr unsigned kPeerStrideBf16 = kSliceBytes / sizeof(uint16_t); // 5,760 BF16 (256B aligned)
constexpr unsigned kMixWorkers = 32u;                            // 32 AIC + 64 AIV

// Persistent workspace layout (4 MiB total, all 4 KiB aligned)
constexpr uint64_t WS_A0_MX   = 0ull;               // 24 * 4096 = 98,304 B (reserve 100 KiB)
constexpr uint64_t WS_SA0_MX  = 100ull * 1024ull;   // 24 * 128 = 3,072 B (reserve 4 KiB)
constexpr uint64_t WS_A1_MX   = 104ull * 1024ull;   // 24 * 4096 = 98,304 B (reserve 100 KiB)
constexpr uint64_t WS_SA1_MX  = 204ull * 1024ull;   // 24 * 128 = 3,072 B (reserve 4 KiB)
constexpr uint64_t WS_X0_BF16 = 208ull * 1024ull;   // 9 * 6144 * 2 = 110.6 KiB (reserve 112 KiB)
constexpr uint64_t WS_X1_BF16 = 320ull * 1024ull;   // 9 * 6144 * 2 = 110.6 KiB (reserve 112 KiB)
constexpr uint64_t WS_HASHES  = 432ull * 1024ull;   // 9 * 48 * 8 = 3,456 B (reserve 8 KiB)
constexpr uint64_t WS_OWNERS  = 440ull * 1024ull;   // 16 * 64 = 1,024 B per-lane owner metadata (reserve 8 KiB)
constexpr uint64_t WS_PART    = 448ull * 1024ull;   // BF16 local WKV (115.2 KiB)
constexpr uint64_t WS_WORD    = 600ull * 1024ull;   // 9 * 5120 * 2 = 90 KiB word scratch for Megakernel
constexpr uint64_t WS_GATHER  = 2400ull * 1024ull;  // 9 * 68 * 256 * 2 = 306 KiB local gather scratch
constexpr uint64_t WS_BYTES   = 4ull * 1024ull * 1024ull;


}  // namespace ag_input

#endif  // DSV41_ENGRAM_HASH_GATHER_TILING_H
